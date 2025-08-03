#!/usr/bin/env python3
"""
Quick GPU Configuration Checker
==============================

This is a lightweight script that checks GPU configuration without heavy dependencies.
Use this if the main check_gpu_usage.py script fails due to missing dependencies.

Usage:
    python check_gpu_config.py
"""

import sys
import os
from pathlib import Path

# Add current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def check_basic_gpu_info():
    """Check basic GPU information without heavy dependencies"""
    print("🔍 Basic GPU Information Check")
    print("=" * 40)
    
    # Check if we can import torch
    try:
        import torch
        torch_available = True
        print("✅ PyTorch is installed")
        
        # Check CUDA
        if torch.cuda.is_available():
            print(f"✅ CUDA is available")
            print(f"   GPU Count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("❌ CUDA is not available")
            
        # Check MPS (Apple Silicon)
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print("✅ Apple Silicon MPS is available")
        
    except ImportError:
        torch_available = False
        print("❌ PyTorch is not installed")
    
    # Check if we can run nvidia-smi
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--version'], 
                               capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("✅ NVIDIA drivers are installed (nvidia-smi available)")
        else:
            print("❌ nvidia-smi command failed")
    except:
        print("❌ NVIDIA drivers not found or nvidia-smi not available")
    
    print()

def check_app_configuration():
    """Check application configuration"""
    print("⚙️  Application Configuration")
    print("=" * 40)
    
    try:
        from app.core.config import settings
        print(f"✅ Configuration loaded successfully")
        print(f"   Embedding Device: {settings.EMBEDDING_DEVICE}")
        print(f"   Embedding Model: {settings.EMBEDDING_MODEL}")
        
        # Check if device setting makes sense
        device = str(settings.EMBEDDING_DEVICE).lower()
        if device == 'cuda':
            print("   📝 Configured to use CUDA (GPU)")
        elif device == 'mps':
            print("   📝 Configured to use Apple Silicon MPS")
        elif device == 'cpu':
            print("   📝 Configured to use CPU")
        else:
            print(f"   ⚠️  Unknown device configuration: {device}")
            
    except ImportError as e:
        print(f"❌ Cannot load app configuration: {e}")
        print("   Make sure you have a .env file with PINECONE_API_KEY set")
    except Exception as e:
        print(f"❌ Configuration error: {e}")
    
    print()

def check_environment_file():
    """Check if .env file exists and has GPU-related settings"""
    print("📁 Environment File Check")
    print("=" * 40)
    
    env_file = Path('.env')
    env_example = Path('.env.example')
    
    if env_file.exists():
        print("✅ .env file exists")
        try:
            with open(env_file, 'r') as f:
                content = f.read()
                
            # Check for GPU-related settings
            if 'EMBEDDING_DEVICE' in content:
                for line in content.split('\n'):
                    if line.startswith('EMBEDDING_DEVICE'):
                        print(f"   {line.strip()}")
            else:
                print("   ⚠️  EMBEDDING_DEVICE not found in .env")
                
            if 'PINECONE_API_KEY' in content and 'your-pinecone-api-key-here' not in content:
                print("   ✅ PINECONE_API_KEY appears to be set")
            else:
                print("   ❌ PINECONE_API_KEY not properly configured")
                
        except Exception as e:
            print(f"   ❌ Error reading .env file: {e}")
    else:
        print("❌ .env file not found")
        if env_example.exists():
            print("   📝 Found .env.example - copy it to .env and configure your settings")
        else:
            print("   📝 No .env.example found either")
    
    print()

def provide_setup_instructions():
    """Provide setup instructions based on findings"""
    print("📋 Setup Instructions")
    print("=" * 40)
    
    # Check what's available
    torch_available = False
    cuda_available = False
    mps_available = False
    
    try:
        import torch
        torch_available = True
        cuda_available = torch.cuda.is_available()
        mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    except ImportError:
        pass
    
    if not torch_available:
        print("1. Install PyTorch:")
        print("   pip install torch")
        print("   For GPU support, visit: https://pytorch.org/get-started/locally/")
        print()
    
    if torch_available:
        if cuda_available:
            print("🎯 GPU Setup (NVIDIA CUDA):")
            print("   Your system supports CUDA! To use GPU:")
            print("   1. Set EMBEDDING_DEVICE=cuda in your .env file")
            print("   2. Restart your application")
            print("   3. You should see significant performance improvements")
        elif mps_available:
            print("🎯 GPU Setup (Apple Silicon):")
            print("   Your system supports MPS! To use GPU:")
            print("   1. Set EMBEDDING_DEVICE=mps in your .env file")
            print("   2. Restart your application")
            print("   3. You should see performance improvements")
        else:
            print("🎯 CPU Setup:")
            print("   No GPU acceleration available")
            print("   1. Set EMBEDDING_DEVICE=cpu in your .env file")
            print("   2. Consider using a smaller embedding model for better performance")
    
    print()
    
    # Environment file instructions
    env_file = Path('.env')
    if not env_file.exists():
        print("📝 Environment File Setup:")
        print("   1. Copy .env.example to .env:")
        print("      cp .env.example .env")
        print("   2. Edit .env and set your PINECONE_API_KEY")
        print("   3. Adjust EMBEDDING_DEVICE as needed (cpu/cuda/mps)")
        print()

def main():
    """Main function"""
    print("🔍 Quick GPU Configuration Checker for HackRX")
    print("=" * 50)
    print()
    
    try:
        check_basic_gpu_info()
        check_app_configuration()
        check_environment_file()
        provide_setup_instructions()
        
        print("=" * 50)
        print("✅ Configuration check completed!")
        print()
        print("💡 Next steps:")
        print("   1. Follow the setup instructions above")
        print("   2. Run 'python check_gpu_usage.py' for detailed analysis")
        print("   3. Test your application with the new settings")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Check interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during check: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
