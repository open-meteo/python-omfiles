FROM quay.io/pypa/manylinux_2_28_x86_64@sha256:0f9ea13290d1f6b5c77cffbade29e127b0b1905a240afa4d79a18f5276c1a08d
RUN python3 -m ensurepip && yum install -y clang && yum clean all

ENV CC=clang
