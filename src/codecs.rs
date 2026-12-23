use bytemuck::Pod;
use numpy::{
    Element, PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods,
    PyUntypedArray,
};
use om_file_format_core::codec::{
    vp4::{self, Transform},
    Layout, Word,
};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

// Keep the existing NumPy wire format. Signed values use zigzag deltas
// over their unsigned bit patterns. Only 16- and 32-bit blocks are vertical.
macro_rules! dispatch {
    ($dtype:ident, $op:ident, $($arg:expr),+) => {{
        let py = $dtype.py();
        if $dtype.is_equiv_to(&numpy::dtype::<i8>(py)) {
            $op::<i8, u8>($($arg,)+ Layout::Horizontal, Transform::Zigzag)
        } else if $dtype.is_equiv_to(&numpy::dtype::<i16>(py)) {
            $op::<i16, u16>($($arg,)+ Layout::Vertical128, Transform::Zigzag)
        } else if $dtype.is_equiv_to(&numpy::dtype::<i32>(py)) {
            $op::<i32, u32>($($arg,)+ Layout::Vertical128, Transform::Zigzag)
        } else if $dtype.is_equiv_to(&numpy::dtype::<i64>(py)) {
            $op::<i64, u64>($($arg,)+ Layout::Horizontal, Transform::Zigzag)
        } else if $dtype.is_equiv_to(&numpy::dtype::<u8>(py)) {
            $op::<u8, u8>($($arg,)+ Layout::Horizontal, Transform::Delta)
        } else if $dtype.is_equiv_to(&numpy::dtype::<u16>(py)) {
            $op::<u16, u16>($($arg,)+ Layout::Vertical128, Transform::Delta)
        } else if $dtype.is_equiv_to(&numpy::dtype::<u32>(py)) {
            $op::<u32, u32>($($arg,)+ Layout::Vertical128, Transform::Delta)
        } else if $dtype.is_equiv_to(&numpy::dtype::<u64>(py)) {
            $op::<u64, u64>($($arg,)+ Layout::Horizontal, Transform::Delta)
        } else {
            Err(PyTypeError::new_err(format!("Unsupported dtype: {}", $dtype)))
        }
    }};
}

fn buffer<T: Pod>(length: usize) -> PyResult<Vec<T>> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(length)
        .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
    output.resize(length, T::zeroed());
    Ok(output)
}

fn encode<T: Element + Pod, W: Word + Pod>(
    array: &Bound<'_, PyUntypedArray>,
    layout: Layout,
    transform: Transform,
) -> PyResult<Py<PyBytes>> {
    let array = array.cast::<PyArrayDyn<T>>()?.try_readonly()?;
    let words = bytemuck::cast_slice::<T, W>(array.as_slice()?);
    let capacity =
        vp4::max_encoded_len::<W>(words.len()).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut output = buffer(capacity)?;
    let written = vp4::encode(words, layout, transform, &mut output)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(array.py(), &output[..written]).unbind())
}

fn decode<'py, T: Element + Pod, W: Word + Pod>(
    data: &Bound<'py, PyBytes>,
    length: usize,
    layout: Layout,
    transform: Transform,
) -> PyResult<Bound<'py, PyUntypedArray>> {
    let mut output = buffer::<T>(length)?;
    vp4::decode(
        data.as_bytes(),
        layout,
        transform,
        bytemuck::cast_slice_mut::<T, W>(&mut output),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray1::from_vec(data.py(), output).as_untyped().clone())
}

/// RustPforCodec codec for compressing and decompressing integer arrays.
///
/// Supports numpy arrays of dtype: int8, int16, int32, int64, uint8, uint16, uint32, uint64.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Debug, Clone)]
pub struct RustPforCodec {}

#[gen_stub_pymethods]
#[pymethods]
impl RustPforCodec {
    /// Create a new RustPforCodec codec instance.
    #[new]
    fn new() -> PyResult<Self> {
        Ok(RustPforCodec {})
    }

    /// Compress a numpy integer array using RustPforCodec.
    ///
    /// Args:
    ///     array: Input numpy array (integer dtype).
    ///     dtype: Numpy dtype of the array.
    ///
    /// Returns:
    ///     Compressed bytes.
    #[pyo3(signature = (array, dtype))]
    fn encode_array<'py>(
        &self,
        array: &Bound<'py, PyUntypedArray>,
        dtype: &Bound<'py, PyArrayDescr>,
    ) -> PyResult<Py<PyBytes>> {
        dispatch!(dtype, encode, array)
    }

    /// Decompress RustPforCodec-compressed bytes into a numpy array.
    ///
    /// Args:
    ///     data: Compressed bytes.
    ///     dtype: Numpy dtype of the output array.
    ///     length: Number of elements in the output array.
    ///
    /// Returns:
    ///     Decompressed numpy array.
    #[pyo3(signature = (data, dtype, length))]
    fn decode_array<'py>(
        &self,
        data: &Bound<'py, PyBytes>,
        dtype: &Bound<'py, PyArrayDescr>,
        length: usize,
    ) -> PyResult<Bound<'py, PyUntypedArray>> {
        dispatch!(dtype, decode, data, length)
    }
}
