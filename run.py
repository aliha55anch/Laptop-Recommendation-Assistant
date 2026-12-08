"""Start the whole application with one command:  python run.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.name == "nt":   # Windows
    VENV_PYTHON = os.path.join(HERE, "venv", "Scripts", "python.exe")
else:
    VENV_PYTHON = os.path.join(HERE, "venv", "bin", "python")


def main():
    os.chdir(HERE)

    if not os.path.exists(VENV_PYTHON):
        print("First run: creating the virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)

    libraries = "import pandas, numpy, matplotlib, sklearn, streamlit, joblib"
    if subprocess.run([VENV_PYTHON, "-c", libraries], capture_output=True).returncode != 0:
        print("Installing the required libraries (this needs the internet)...")
        subprocess.run([VENV_PYTHON, "-m", "pip", "install", "-r", "requirements.txt"],
                       check=True)

    try:
        subprocess.run([VENV_PYTHON, "-m", "streamlit", "run", "app.py",
                        "--server.address", "localhost", *sys.argv[1:]])
    except KeyboardInterrupt:
        print("Application stopped.")


if __name__ == "__main__":
    main()
