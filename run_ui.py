"""
Simple script to launch the Streamlit UI.
This script checks dependencies and launches the web interface.
"""

import subprocess
import sys
import os


def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'streamlit', 'torch', 'torchaudio', 'librosa', 
        'numpy', 'matplotlib', 'plotly', 'scikit-learn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    return missing_packages


def install_dependencies():
    """Install missing dependencies."""
    print("Installing missing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False


def launch_streamlit():
    """Launch the Streamlit app."""
    print("🚀 Launching Streamlit UI...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print("\n👋 Streamlit app stopped.")
    except Exception as e:
        print(f"❌ Failed to launch Streamlit: {e}")


def main():
    """Main function."""
    print("🎵 Music Genre Classification UI Launcher")
    print("=" * 50)
    
    # Check dependencies
    missing = check_dependencies()
    
    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("Installing dependencies...")
        
        if not install_dependencies():
            print("Please install dependencies manually:")
            print("pip install -r requirements.txt")
            return
        
        # Check again
        missing = check_dependencies()
        if missing:
            print(f"❌ Still missing packages: {', '.join(missing)}")
            return
    
    print("✅ All dependencies are installed!")
    
    # Launch Streamlit
    launch_streamlit()


if __name__ == "__main__":
    main()
