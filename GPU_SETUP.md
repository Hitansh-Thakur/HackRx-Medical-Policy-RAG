# GPU Acceleration Setup Guide

This guide helps you configure GPU acceleration for the HackRX Document Q&A system to significantly improve embedding generation performance.

## 🚀 Quick Setup

### 1. Check Your Hardware
```bash
# Run the GPU detection script
python check_gpu_config.py
```

### 2. Configure Environment
```bash
# Copy example environment file
cp .env.example .env

# Edit .env file and set:
EMBEDDING_DEVICE=cuda  # For NVIDIA GPUs
# OR
EMBEDDING_DEVICE=mps   # For Apple Silicon Macs
```

### 3. Test GPU Acceleration
```bash
# Run comprehensive GPU test
python check_gpu_usage.py

# Test CUDA embeddings specifically
python test_cuda_embeddings.py
```

## 🖥️ Supported Devices

### NVIDIA CUDA GPUs
- **Configuration**: `EMBEDDING_DEVICE=cuda`
- **Requirements**: CUDA-compatible GPU, NVIDIA drivers
- **Performance**: 5-20x faster than CPU
- **Memory**: Requires 2-8GB GPU memory depending on model

### Apple Silicon (M1/M2/M3)
- **Configuration**: `EMBEDDING_DEVICE=mps`
- **Requirements**: Apple Silicon Mac
- **Performance**: 3-10x faster than CPU
- **Memory**: Uses unified memory architecture

### Multi-GPU Systems
- **Configuration**: `EMBEDDING_DEVICE=cuda:0` (for GPU 0)
- **Options**: `cuda:0`, `cuda:1`, `cuda:2`, etc.
- **Use Case**: Specify exact GPU for multi-GPU systems

### CPU Fallback
- **Configuration**: `EMBEDDING_DEVICE=cpu`
- **Use Case**: When no GPU acceleration is available
- **Performance**: Baseline performance, works everywhere

## ⚙️ Advanced Configuration

### Embedding Settings
```bash
# In your .env file:
EMBEDDING_DEVICE=cuda
EMBEDDING_BATCH_SIZE=32      # Increase for more GPU memory
EMBEDDING_MAX_LENGTH=512     # Maximum text length
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
```

### Memory Optimization
- **Small GPU (4GB)**: `EMBEDDING_BATCH_SIZE=8`
- **Medium GPU (8GB)**: `EMBEDDING_BATCH_SIZE=32`
- **Large GPU (16GB+)**: `EMBEDDING_BATCH_SIZE=64`

### Troubleshooting OOM Errors
If you get "out of memory" errors:
1. Reduce `EMBEDDING_BATCH_SIZE` to 8 or 16
2. Use a smaller model like `sentence-transformers/all-MiniLM-L6-v2`
3. Reduce `EMBEDDING_MAX_LENGTH` to 256

## 📊 Performance Comparison

| Device Type | Batch Size | Texts/Second | Memory Usage |
|-------------|------------|-------------|--------------|
| CPU         | 32         | 5-15        | 2GB RAM     |
| CUDA (RTX 3080) | 32     | 80-150      | 4GB VRAM    |
| CUDA (RTX 4090) | 64     | 200-400     | 6GB VRAM    |
| Apple M2 Pro    | 32     | 40-80       | 4GB Unified |

## 🛠️ Installation Requirements

### For NVIDIA CUDA
```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Or use the requirements.txt (already includes CUDA support)
pip install -r requirements.txt
```

### For Apple Silicon
```bash
# PyTorch automatically detects MPS support
pip install torch torchvision torchaudio

# Or use the requirements.txt
pip install -r requirements.txt
```

## 🔧 Diagnostic Commands

### Check GPU Status
```bash
# Quick configuration check
python check_gpu_config.py

# Detailed GPU analysis
python check_gpu_usage.py

# NVIDIA GPU monitoring
nvidia-smi

# Test embedding performance
python test_cuda_embeddings.py
```

### Environment Setup
```bash
# Interactive environment setup
python setup_env.py

# Check current configuration
python -c "from app.core.config import settings; print(f'Device: {settings.EMBEDDING_DEVICE}')"
```

## 🚨 Common Issues

### Issue: CUDA not available
**Solution**: Install NVIDIA drivers and CUDA toolkit
```bash
# Check CUDA installation
nvcc --version
nvidia-smi
```

### Issue: Out of memory errors
**Solutions**:
1. Reduce batch size: `EMBEDDING_BATCH_SIZE=8`
2. Use smaller model: `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`
3. Close other GPU applications

### Issue: Slow performance on GPU
**Solutions**:
1. Increase batch size: `EMBEDDING_BATCH_SIZE=64`
2. Check GPU utilization: `nvidia-smi`
3. Verify model is on GPU: `python check_gpu_usage.py`

## 📈 Performance Monitoring

The system includes built-in performance monitoring:
- GPU memory usage tracking
- Batch processing optimization
- Automatic fallback to smaller batches on OOM
- Memory cache management

## 🎯 Recommendations

### For Development
- Use CPU or small GPU setup
- `EMBEDDING_BATCH_SIZE=8`
- Enable debug logging

### For Production
- Use dedicated GPU server
- `EMBEDDING_BATCH_SIZE=32-64`
- Monitor GPU memory usage
- Set up proper error handling

### For High-Volume Processing
- Use multiple GPUs
- Implement model parallelism
- Consider model quantization
- Use async processing queues

## 📚 Additional Resources

- [PyTorch CUDA Documentation](https://pytorch.org/docs/stable/cuda.html)
- [NVIDIA GPU Selection Guide](https://developer.nvidia.com/gpu-selection-guide)
- [Apple Metal Performance Shaders](https://developer.apple.com/metal/pytorch/)
- [Sentence Transformers Documentation](https://www.sbert.net/)

## 🤝 Getting Help

If you encounter issues:
1. Run the diagnostic scripts
2. Check the logs for specific error messages
3. Verify your hardware compatibility
4. Update drivers and dependencies
5. Consider using CPU as fallback for development
