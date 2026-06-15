import os
import sys

# Append the project directories to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from app_dashboard import run_dashboard

if __name__ == "__main__":
    run_dashboard()
