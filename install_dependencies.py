"""
Installation script for Music Genre Classification dependencies.
This script will install all required packages for the application.
"""

import subprocess
import sys
import os


def install_package(package):
    """Install a single package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False


def main():
    """Main installation function."""
    print("🎵 Music Genre Classification - Dependency Installer")
    print("=" * 60)
    
    # Check if requirements.txt exists
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found!")
        print("Please make sure you're running this script from the project directory.")
        return
    
    print("📦 Installing dependencies from requirements.txt...")
    print("This may take a few minutes...")
    print()
    
    try:
        # Install all packages from requirements.txt
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✅ All dependencies installed successfully!")
            print()
            print("🚀 You can now run the application:")
            print("   streamlit run app.py")
            print()
            print("Or use the batch file:")
            print("   start_ui.bat")
        else:
            print("❌ Some dependencies failed to install.")
            print("Error output:")
            print(result.stderr)
            print()
            print("Try installing manually:")
            print("pip install -r requirements.txt")
            
    except Exception as e:
        print(f"❌ Installation failed: {e}")
        print()
        print("Try installing manually:")
        print("pip install -r requirements.txt")


if __name__ == "__main__":
    main()
