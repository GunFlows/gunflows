ARG BASE=nadrino/gundam-ci-base:v1.0.0
FROM ${BASE}
ARG GPU=0
ARG CUDA_ARCHS="86;89"
ARG GUNDAM_REF=1b8a7ed0

RUN if [ "$GPU" = 1 ]; then \
      apt-get update \
   && apt-get install -y --no-install-recommends git wget ca-certificates cmake build-essential python3-pip python3-dev \
   && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
   && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb \
   && apt-get update && apt-get install -y --no-install-recommends cuda-toolkit-12-4 \
   && rm -rf /var/lib/apt/lists/* \
   && python3 -m pip install --no-cache-dir --upgrade pip \
   && python3 -m pip install --no-cache-dir pybind11; \
    fi
ENV PATH=/usr/local/cuda/bin:${PATH}

RUN git clone -q --recurse-submodules -b experimental/BackendsImplementations https://github.com/gundam-organization/gundam.git /opt/gundam/src \
 && cd /opt/gundam/src && git checkout -q ${GUNDAM_REF} && git submodule update -q --init --recursive \
 && sed -i 's|^  .def("getParameterValue", &Parameter::getParameterValue)$|&\n  .def("getParameterLimits", [](const Parameter\& this_){ return std::make_pair(this_.getParameterLimits().min, this_.getParameterLimits().max); })\n  .def("getPhysicalLimits", [](const Parameter\& this_){ return std::make_pair(this_.getPhysicalLimits().min, this_.getPhysicalLimits().max); })|' \
        src/PythonInterface/src/PythonInterface.cpp \
 && grep -q getPhysicalLimits src/PythonInterface/src/PythonInterface.cpp

RUN cmake -S /opt/gundam/src -B /opt/gundam/build -D CMAKE_INSTALL_PREFIX=/opt/gundam/install -D CMAKE_BUILD_TYPE=Release \
          -D WITH_PYTHON_INTERFACE=ON -D pybind11_DIR="$(python3 -m pybind11 --cmakedir)" -D CMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
 && cmake --build /opt/gundam/build -j"$(nproc)" --target install \
 && rm -rf /opt/gundam/build

ENV PATH=/opt/gundam/install/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/gundam/install/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}} \
    PYTHONPATH=/opt/gundam/install/lib${PYTHONPATH:+:${PYTHONPATH}}

COPY . /opt/gunflows
RUN if [ "$GPU" = 1 ]; then index=cu124; else index=cpu; fi \
 && python3 -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/${index} \
 && python3 -m pip install --no-cache-dir /opt/gunflows jupyterlab

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root"]
