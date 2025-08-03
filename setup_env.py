#!/usr/bin/env python3
"""
Environment Setup Helper
========================

This script helps set up the .env file properly to fix the missing PINECONE_API_KEY error.
It can run without heavy dependencies and helps configure the environment.

Usage:
    python setup_env.py
"""

import os
from pathlib import Path

def create_env_file():
    """Create .env file from .env.example with user input"""
    print("🔧 Environment Setup Helper")
    print("=" * 40)
    
    env_file = Path('.env')
    env_example = Path('.env.example')
    
    # Check if .env already exists
    if env_file.exists():
        print("⚠️  .env file already exists!")
        overwrite = input("Do you want to overwrite it? (y/N): ").lower().strip()
        if overwrite != 'y':
            print("Setup cancelled.")
            return
    
    # Check for .env.example
    if not env_example.exists():
        print("❌ .env.example file not found!")
        print("Creating a basic .env template...")
        create_basic_env_template()
        return
    
    # Read .env.example
    try:
        with open(env_example, 'r') as f:
            template_content = f.read()
    except Exception as e:
        print(f"❌ Error reading .env.example: {e}")
        return
    
    print("📝 Setting up your .env file...")
    print()
    
    # Get Pinecone API key
    print("🔑 Pinecone Configuration:")
    print("   You need a Pinecone API key to use this application.")
    print("   Get one from: https://app.pinecone.io/")
    print()
    
    pinecone_key = input("Enter your Pinecone API Key (or press Enter to use placeholder): ").strip()
    if not pinecone_key:
        pinecone_key = "your-pinecone-api-key-here"
        print("⚠️  Using placeholder - remember to update this later!")
    
    # Get GPU preference
    print("\n🖥️  GPU Configuration:")
    print("   Choose your preferred device:")
    print("   1. cpu    - Use CPU (works everywhere, slower)")
    print("   2. cuda   - Use NVIDIA GPU (faster, requires CUDA)")
    print("   3. mps    - Use Apple Silicon GPU (faster on M1/M2 Macs)")
    print()
    
    device_choice = input("Enter your choice (1/2/3) or press Enter for CPU: ").strip()
    
    device_map = {
        '1': 'cpu',
        '2': 'cuda', 
        '3': 'mps',
        '': 'cpu'
    }
    
    device = device_map.get(device_choice, 'cpu')
    print(f"Selected device: {device}")
    
    # Replace placeholders in template
    env_content = template_content
    env_content = env_content.replace('your-pinecone-api-key-here', pinecone_key)
    env_content = env_content.replace('EMBEDDING_DEVICE=cpu', f'EMBEDDING_DEVICE={device}')
    
    # Write .env file
    try:
        with open(env_file, 'w') as f:
            f.write(env_content)
        print(f"\n✅ Successfully created .env file!")
        
        # Show what was configured
        print("\n📋 Configuration Summary:")
        print(f"   Pinecone API Key: {'✅ Set' if pinecone_key != 'your-pinecone-api-key-here' else '⚠️  Placeholder'}")
        print(f"   Embedding Device: {device}")
        
    except Exception as e:
        print(f"❌ Error writing .env file: {e}")

def create_basic_env_template():
    """Create a basic .env template if .env.example doesn't exist"""
    basic_template = """# Pinecone Configuration
PINECONE_API_KEY=your-pinecone-api-key-here
PINECONE_ENVIRONMENT=us-west1-gcp-free
PINECONE_INDEX_NAME=hackrx-documents
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# LLM Provider Configuration
LLM_PROVIDER=g4f.Provider.Blackbox
LLM_MODEL=gpt-4o
LLM_TEMPERATURE=0.1
LLM_MAX_TOKENS=1000

# Embedding Model Configuration
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
EMBEDDING_DIMENSION=1024
EMBEDDING_DEVICE=cpu

# Text Processing Configuration
MAX_CHUNK_SIZE=800
CHUNK_OVERLAP=100
TOP_K_RESULTS=5
MIN_CHUNK_SIZE=50
SIMILARITY_THRESHOLD=0.1

# Document Processing Configuration
SUPPORTED_FORMATS=pdf,docx,txt
MAX_FILE_SIZE_MB=50
DOWNLOAD_TIMEOUT=30

# Application Settings
APP_NAME=HackRX Document Q&A
DEBUG=False
LOG_LEVEL=INFO
API_VERSION=1.0.0

# API Authentication Settings
API_KEY_ENABLED=True
API_KEYS=hackrx-2024-prod-abc123,hackrx-2024-dev-xyz789
API_KEY_HEADER=Authorization
"""
    
    try:
        with open('.env', 'w') as f:
            f.write(basic_template)
        print("✅ Created basic .env file with default settings")
        print("⚠️  Remember to set your PINECONE_API_KEY!")
    except Exception as e:
        print(f"❌ Error creating .env file: {e}")

def check_current_config():
    """Check current configuration if .env exists"""
    env_file = Path('.env')
    
    if not env_file.exists():
        print("❌ No .env file found")
        return
    
    print("📋 Current Configuration:")
    print("=" * 30)
    
    try:
        with open(env_file, 'r') as f:
            lines = f.readlines()
        
        important_settings = [
            'PINECONE_API_KEY',
            'EMBEDDING_DEVICE',
            'EMBEDDING_MODEL',
            'LLM_PROVIDER'
        ]
        
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):
                for setting in important_settings:
                    if line.startswith(f'{setting}='):
                        value = line.split('=', 1)[1]
                        if setting == 'PINECONE_API_KEY':
                            if 'your-pinecone-api-key-here' in value:
                                print(f"   {setting}: ⚠️  Not configured")
                            else:
                                print(f"   {setting}: ✅ Set ({value[:8]}...)")
                        else:
                            print(f"   {setting}: {value}")
                        break
        
    except Exception as e:
        print(f"❌ Error reading configuration: {e}")

def test_torch_availability():
    """Test if torch is available and what devices are supported"""
    print("\n🧪 Testing PyTorch Availability:")
    print("=" * 35)
    
    try:
        import torch
        print("✅ PyTorch is installed")
        print(f"   Version: {torch.__version__}")
        
        if torch.cuda.is_available():
            print("✅ CUDA is available")
            print(f"   GPU Count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("❌ CUDA not available")
        
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print("✅ Apple Silicon MPS available")
        else:
            print("❌ MPS not available")
            
    except ImportError:
        print("❌ PyTorch not installed")
        print("   Install with: pip install torch")

def main():
    """Main function"""
    print("🚀 HackRX Environment Setup Helper")
    print("=" * 40)
    print()
    
    # Check current status
    check_current_config()
    
    # Test torch
    test_torch_availability()
    
    print()
    print("Choose an option:")
    print("1. Create/Update .env file")
    print("2. Exit")
    
    choice = input("\nEnter your choice (1/2): ").strip()
    
    if choice == '1':
        create_env_file()
        print("\n🎉 Setup complete!")
        print("\nNext steps:")
        print("1. Make sure to set a real Pinecone API key if you haven't")
        print("2. Install dependencies: pip install -r requirements.txt")
        print("3. Start the application: python run.py")
    else:
        print("Setup cancelled.")

if __name__ == "__main__":
    main()
