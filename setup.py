from setuptools import setup, find_packages

setup(
    name="v2rt",
    version="0.2.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "chromadb==0.4.22",
        "sentence-transformers>=2.2.0",
        "spacy>=3.7.0",
        "python-docx>=0.8.11",
        "PyPDF2>=3.0.0",
        "pandas>=2.0.0",
        "openpyxl>=3.1.0",
        "loguru>=0.7.0",
        "pydantic>=2.0.0",
        "python-magic>=0.4.27",
        "python-magic-bin>=0.4.14; sys_platform == 'win32'",
    ],
    python_requires=">=3.8",
) 