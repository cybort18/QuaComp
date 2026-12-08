import os
import sys
from setuptools import setup

try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext
    has_pybind11 = True
except ImportError:
    has_pybind11 = False


def _platform_compile_and_link_args(enable_openmp: bool = True):
    """Return optimized compiler and linker flags for MSVC, GCC, and Apple Clang."""
    compile_args = []
    link_args = []

    if sys.platform == "win32":
        compile_args.extend(["/O2", "/fp:fast"])
        if enable_openmp:
            compile_args.append("/openmp")
    elif sys.platform == "darwin":
        compile_args.extend(["-O3"])
        if enable_openmp:
            # Support Homebrew libomp on Apple Silicon / Intel macOS when available
            for prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
                inc_dir = os.path.join(prefix, "include")
                lib_dir = os.path.join(prefix, "lib")
                if os.path.isdir(inc_dir) and os.path.isdir(lib_dir):
                    compile_args.extend([f"-I{inc_dir}"])
                    link_args.extend([f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"])
                    break
            compile_args.extend(["-Xpreprocessor", "-fopenmp"])
            link_args.extend(["-lomp"])
    else:
        compile_args.extend(["-O3"])
        if enable_openmp:
            compile_args.append("-fopenmp")
            link_args.append("-fopenmp")

    return compile_args, link_args


class BuildExtOptional(build_ext if has_pybind11 else object):
    """
    Subclass build_ext to allow optional C++17 extension compilation with automatic
    OpenMP retry fallback (if libomp/OpenMP is unavailable, retries single-threaded -O3
    before falling back safely to pure Python/NumPy).
    """
    def build_extension(self, ext):
        try:
            super().build_extension(ext)
            return
        except Exception as omp_err:
            # Retry once without OpenMP flags so hosts lacking libomp still get C++17 zero-copy kernels
            print(f"\n[QuaComp] INFO: OpenMP C++ build failed ({omp_err}); retrying C++17 build without OpenMP...")
            no_omp_compile, no_omp_link = _platform_compile_and_link_args(enable_openmp=False)
            ext.extra_compile_args = no_omp_compile
            ext.extra_link_args = no_omp_link
            try:
                super().build_extension(ext)
                return
            except Exception as e:
                print(f"\n[QuaComp] WARNING: Optional C++ extension '{ext.name}' failed to build: {e}")
                print("[QuaComp] NOTE: QuaComp will automatically fallback to CPython/NumPy engine.\n")


ext_modules = []
cmdclass = {}

if has_pybind11 and os.path.exists(os.path.join("src", "engine", "cpp", "fusion.cpp")):
    extra_compile_args, extra_link_args = _platform_compile_and_link_args(enable_openmp=True)
    ext_modules = [
        Pybind11Extension(
            "quacomp_cpp",
            [os.path.join("src", "engine", "cpp", "fusion.cpp")],
            include_dirs=[os.path.join("src", "engine", "cpp")],
            cxx_std=17,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            optional=True,
        )
    ]
    cmdclass = {"build_ext": BuildExtOptional}

if __name__ == "__main__":
    setup(
        ext_modules=ext_modules,
        cmdclass=cmdclass,
    )
