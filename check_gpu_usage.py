#!/usr/bin/env python3
"""
GPU Usage Detection Script
=========================

This script checks if the models are using GPU or CPU for processing.
It analyzes:
1. PyTorch CUDA availability
2. Current embedding device configuration
3. Actual device being used by the embedding model
4. GPU memory usage if available
5. System GPU information

Usage:
    python check_gpu_usage.py
"""

import sys
import os
from pathlib import Path

# Add current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

try:
    import torch
    from app.core.config import settings
    from app.services.embedder import embedding_service
    import logging
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please ensure you're running this from the project root directory with proper dependencies installed.")
    sys.exit(1)

def check_pytorch_gpu():
    """Check PyTorch GPU availability and configuration"""
    print("🔍 PyTorch GPU Information")
    print("=" * 40)
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {'✅ Yes' if cuda_available else '❌ No'}")
    
    if cuda_available:
        # GPU count
        gpu_count = torch.cuda.device_count()
        print(f"GPU Count: {gpu_count}")
        
        # Current device
        current_device = torch.cuda.current_device()
        print(f"Current Device: {current_device}")
        
        # GPU names and memory
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
            
            # Memory usage
            if i == current_device:
                allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
                cached = torch.cuda.memory_reserved(i) / (1024**3)  # GB
                print(f"  Memory - Allocated: {allocated:.2f} GB, Cached: {cached:.2f} GB")
    else:
        print("No CUDA-capable GPUs detected")
    
    # Check if MPS (Apple Silicon) is available
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("🍎 Apple Silicon MPS: ✅ Available")
    
    print()

def check_configuration():
    """Check application configuration for device settings"""
    print("⚙️  Application Configuration")
    print("=" * 40)
    
    print(f"Embedding Device (Config): {settings.EMBEDDING_DEVICE}")
    print(f"Embedding Model: {settings.EMBEDDING_MODEL}")
    print(f"Embedding Dimension: {settings.EMBEDDING_DIMENSION}")
    print(f"Embedding Batch Size: {settings.EMBEDDING_BATCH_SIZE}")
    print(f"Embedding Max Length: {settings.EMBEDDING_MAX_LENGTH}")
    
    # Validate configuration
    device_config = settings.EMBEDDING_DEVICE.lower()
    if device_config == 'cuda' and not torch.cuda.is_available():
        print("⚠️  WARNING: CUDA configured but not available!")
    elif device_config == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
        print("⚠️  WARNING: MPS configured but not available!")
    elif device_config.startswith('cuda:'):
        device_id = int(device_config.split(':')[1])
        if torch.cuda.is_available() and device_id >= torch.cuda.device_count():
            print(f"⚠️  WARNING: CUDA device {device_id} configured but only {torch.cuda.device_count()} devices available!")
    
    print()

def check_embedding_service():
    """Check the actual device being used by the embedding service"""
    print("🤖 Embedding Service Device Usage")
    print("=" * 40)
    
    try:
        # Get device information from the enhanced embedding service
        device_info = embedding_service.get_device_info()
        
        print(f"Configured Device: {device_info['device']}")
        print(f"Device Type: {device_info['device_type']}")
        
        if device_info['is_cuda']:
            print(f"✅ Using CUDA GPU: {device_info.get('cuda_device_name', 'Unknown')}")
            print(f"   Device ID: {device_info.get('cuda_device_id', 0)}")
            print(f"   GPU Count: {device_info.get('cuda_device_count', 1)}")
            
            # Memory information
            total_mb = device_info.get('cuda_memory_total', 0) / (1024 * 1024)
            allocated_mb = device_info.get('cuda_memory_allocated', 0) / (1024 * 1024)
            cached_mb = device_info.get('cuda_memory_cached', 0) / (1024 * 1024)
            
            print(f"   GPU Memory: {total_mb:.1f} MB total")
            print(f"   Allocated: {allocated_mb:.2f} MB")
            print(f"   Cached: {cached_mb:.2f} MB")
            
        elif device_info['is_mps']:
            print("✅ Using Apple Silicon MPS")
        else:
            print("⚠️  Using CPU")
        
        # Get model memory usage
        memory_info = embedding_service.get_model_memory_usage()
        print(f"\nModel Information:")
        print(f"   Parameters: {memory_info['parameter_count']:,}")
        print(f"   Model Size: {memory_info['parameter_size_mb']:.1f} MB")
        print(f"   Estimated Memory: {memory_info['model_size_estimate_mb']:.1f} MB")
        
        # Test embedding generation
        print(f"\n🧪 Testing Embedding Generation:")
        test_texts = ["This is a test sentence.", "Another test for GPU processing."]
        
        import time
        start_time = time.time()
        embeddings = embedding_service.embed(test_texts)
        end_time = time.time()
        
        print(f"   Generated {len(embeddings)} embeddings in {end_time - start_time:.3f} seconds")
        print(f"   Embedding dimension: {len(embeddings[0]) if embeddings else 0}")
        
        # Clear GPU cache after test
        embedding_service.clear_gpu_cache()
                
    except Exception as e:
        print(f"❌ Error checking embedding service: {e}")
        import traceback
        traceback.print_exc()
    
    print()

def test_gpu_performance():
    """Test actual GPU performance with a simple operation"""
    print("🚀 GPU Performance Test")
    print("=" * 40)
    
    if not torch.cuda.is_available():
        print("⚠️  CUDA not available - skipping performance test")
        return
    
    try:
        import time
        
        # Test CPU performance
        print("Testing CPU performance...")
        start_time = time.time()
        x_cpu = torch.randn(1000, 1000)
        y_cpu = torch.randn(1000, 1000)
        result_cpu = torch.mm(x_cpu, y_cpu)
        cpu_time = time.time() - start_time
        print(f"CPU Matrix Multiplication (1000x1000): {cpu_time:.4f} seconds")
        
        # Test GPU performance
        print("Testing GPU performance...")
        start_time = time.time()
        x_gpu = torch.randn(1000, 1000).cuda()
        y_gpu = torch.randn(1000, 1000).cuda()
        torch.cuda.synchronize()  # Wait for GPU operations
        start_gpu = time.time()
        result_gpu = torch.mm(x_gpu, y_gpu)
        torch.cuda.synchronize()  # Wait for GPU operations
        gpu_time = time.time() - start_gpu
        print(f"GPU Matrix Multiplication (1000x1000): {gpu_time:.4f} seconds")
        
        # Calculate speedup
        speedup = cpu_time / gpu_time if gpu_time > 0 else 0
        print(f"GPU Speedup: {speedup:.2f}x faster than CPU")
        
    except Exception as e:
        print(f"❌ Error during performance test: {e}")
    
    print()

def check_system_info():
    """Check system information related to GPU"""
    print("💻 System Information")
    print("=" * 40)
    
    # Python version
    print(f"Python Version: {sys.version.split()[0]}")
    
    # PyTorch version
    print(f"PyTorch Version: {torch.__version__}")
    
    # CUDA version (if available)
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Try to get additional GPU info using other methods
    try:
        import subprocess
        
        # Try nvidia-smi command
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True, timeout=5)
        
        if result.returncode == 0:
            print("\n🖥️  NVIDIA GPU Information (nvidia-smi):")
            lines = result.stdout.strip().split('\n')
            for i, line in enumerate(lines):
                if line.strip():
                    parts = line.split(', ')
                    if len(parts) >= 3:
                        name, total_mem, used_mem = parts[0], parts[1], parts[2]
                        print(f"  GPU {i}: {name}")
                        print(f"    Memory: {used_mem} MB / {total_mem} MB used")
    except:
        print("nvidia-smi not available or failed")
    
    print()

def recommend_settings():
    """Provide recommendations based on the analysis"""
    print("💡 Recommendations")
    print("=" * 40)
    
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        
        if settings.EMBEDDING_DEVICE.lower() == 'cpu':
            print("⚠️  You have GPU(s) available but are configured to use CPU")
            print("   Consider changing EMBEDDING_DEVICE to 'cuda' in your .env file")
            print("   This could significantly speed up embedding generation")
        elif settings.EMBEDDING_DEVICE.lower() == 'cuda':
            print("✅ Good: You're configured to use GPU")
            if gpu_count > 1:
                print(f"   Note: You have {gpu_count} GPUs available")
                print("   You can specify a specific GPU with 'cuda:0', 'cuda:1', etc.")
        
        # Memory recommendations
        for i in range(gpu_count):
            total_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            if total_memory < 4:
                print(f"⚠️  GPU {i} has only {total_memory:.1f} GB memory")
                print("   Consider using a smaller embedding model if you encounter OOM errors")
    
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        if settings.EMBEDDING_DEVICE.lower() == 'cpu':
            print("⚠️  You're on Apple Silicon but using CPU")
            print("   Consider changing EMBEDDING_DEVICE to 'mps' for better performance")
        elif settings.EMBEDDING_DEVICE.lower() == 'mps':
            print("✅ Good: You're using Apple Silicon MPS acceleration")
    
    else:
        print("ℹ️   No GPU acceleration available - using CPU is appropriate")
        print("   Consider using a smaller embedding model for faster processing")
    
    print()

def main():
    """Main function to run all checks"""
    print("🔍 GPU Usage Detection for HackRX Document Q&A System")
    print("=" * 60)
    print()
    
    try:
        # Run all checks
        check_pytorch_gpu()
        check_configuration()
        check_embedding_service()
        test_gpu_performance()
        check_system_info()
        recommend_settings()
        
        print("=" * 60)
        print("✅ GPU usage analysis completed!")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Analysis interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
