# Python Project

This is a Python project with a standard development environment setup.

## Project Structure

```
.
├── src/            # Source code directory
├── data/           # Data files directory
├── requirements.txt # Project dependencies
└── README.md       # This file
```

## Setup

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Development

- Place your Python source code in the `src` directory
- Store data files in the `data` directory
- Add new dependencies to `requirements.txt` using:
```bash
pip freeze > requirements.txt
``` 