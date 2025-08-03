from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
from typing import List, Union
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self):
        self.model_name = settings.EMBEDDING_MODEL
        self.device = self._get_optimal_device()
        
        logger.info(f"Initializing embedding model: {self.model_name}")
        logger.info(f"Target device: {self.device}")
        
        # Load tokenizer and model
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            
            # Move to device and set to eval mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Verify model is on correct device
            actual_device = next(self.model.parameters()).device
            logger.info(f"Embedding model loaded successfully on device: {actual_device}")
            logger.info(f"Model dimension: {settings.EMBEDDING_DIMENSION}")
            
            # Test GPU memory if using CUDA
            if self.device.type == 'cuda':
                self._log_gpu_memory_info()
                
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            logger.warning("Falling back to CPU...")
            self.device = torch.device("cpu")
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model = self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded on CPU as fallback")
    
    def _get_optimal_device(self) -> torch.device:
        """Determine the optimal device based on configuration and availability"""
        config_device = settings.EMBEDDING_DEVICE.lower()
        
        if config_device == "cuda":
            if torch.cuda.is_available():
                device = torch.device("cuda")
                logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
                return device
            else:
                logger.warning("CUDA requested but not available, falling back to CPU")
                return torch.device("cpu")
        
        elif config_device == "mps":
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = torch.device("mps")
                logger.info("Using Apple Silicon MPS device")
                return device
            else:
                logger.warning("MPS requested but not available, falling back to CPU")
                return torch.device("cpu")
        
        elif config_device.startswith("cuda:"):
            # Specific CUDA device requested
            if torch.cuda.is_available():
                device_id = int(config_device.split(":")[1])
                if device_id < torch.cuda.device_count():
                    device = torch.device(config_device)
                    logger.info(f"Using specific CUDA device {device_id}: {torch.cuda.get_device_name(device_id)}")
                    return device
                else:
                    logger.warning(f"CUDA device {device_id} not available, using default CUDA device")
                    return torch.device("cuda")
            else:
                logger.warning("CUDA requested but not available, falling back to CPU")
                return torch.device("cpu")
        
        else:
            # Default to CPU
            logger.info("Using CPU device")
            return torch.device("cpu")
    
    def _log_gpu_memory_info(self):
        """Log GPU memory information if using CUDA"""
        if self.device.type == 'cuda':
            try:
                device_id = self.device.index if self.device.index is not None else 0
                total_memory = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)  # GB
                allocated = torch.cuda.memory_allocated(device_id) / (1024**3)  # GB
                cached = torch.cuda.memory_reserved(device_id) / (1024**3)  # GB
                
                logger.info(f"GPU Memory - Total: {total_memory:.1f} GB, "
                          f"Allocated: {allocated:.3f} GB, Cached: {cached:.3f} GB")
            except Exception as e:
                logger.warning(f"Could not get GPU memory info: {e}")
    
    def embed(self, texts: Union[str, List[str]], batch_size: int = None) -> List[List[float]]:
        """Generate embeddings for input text(s) with optimized batching"""
        if isinstance(texts, str):
            texts = [texts]
        
        if not texts:
            return []
        
        # Use configured batch size if not specified
        if batch_size is None:
            batch_size = settings.EMBEDDING_BATCH_SIZE
        
        try:
            # Process in batches for better GPU utilization
            all_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize with truncation and padding
                encoded_input = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=settings.EMBEDDING_MAX_LENGTH,
                    return_tensors='pt'
                ).to(self.device)

                with torch.no_grad():
                    model_output = self.model(**encoded_input)
                
                # Use CLS token as embedding
                embeddings = model_output.last_hidden_state[:, 0]
                # Normalize to unit length (for cosine similarity)
                embeddings = F.normalize(embeddings, p=2, dim=1)
                
                # Move to CPU for final processing to save GPU memory
                batch_embeddings = embeddings.cpu().numpy().tolist()
                all_embeddings.extend(batch_embeddings)
                
                # Clear GPU cache if using CUDA to prevent memory buildup
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
            
            logger.debug(f"Generated embeddings for {len(texts)} texts using device: {self.device}")
            return all_embeddings
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error(f"GPU out of memory error: {e}")
                logger.info("Trying with smaller batch size...")
                # Recursively try with smaller batch size
                if batch_size > 1:
                    return self.embed(texts, batch_size // 2)
                else:
                    logger.error("Cannot process even single text due to memory constraints")
                    raise
            else:
                logger.error(f"Runtime error generating embeddings: {e}")
                raise
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def get_dimension(self) -> int:
        """Get the embedding dimension"""
        return settings.EMBEDDING_DIMENSION
    
    def get_device_info(self) -> dict:
        """Get information about the current device"""
        device_info = {
            "device": str(self.device),
            "device_type": self.device.type,
            "is_cuda": self.device.type == 'cuda',
            "is_mps": self.device.type == 'mps',
            "is_cpu": self.device.type == 'cpu'
        }
        
        if self.device.type == 'cuda':
            device_id = self.device.index if self.device.index is not None else 0
            device_info.update({
                "cuda_device_id": device_id,
                "cuda_device_name": torch.cuda.get_device_name(device_id),
                "cuda_device_count": torch.cuda.device_count(),
                "cuda_memory_total": torch.cuda.get_device_properties(device_id).total_memory,
                "cuda_memory_allocated": torch.cuda.memory_allocated(device_id),
                "cuda_memory_cached": torch.cuda.memory_reserved(device_id)
            })
        
        return device_info
    
    def clear_gpu_cache(self):
        """Clear GPU cache if using CUDA"""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            logger.debug("GPU cache cleared")
    
    def get_model_memory_usage(self) -> dict:
        """Get model memory usage information"""
        import sys
        
        # Get model parameter count
        param_count = sum(p.numel() for p in self.model.parameters())
        param_size = sum(p.numel() * p.element_size() for p in self.model.parameters())
        
        memory_info = {
            "parameter_count": param_count,
            "parameter_size_bytes": param_size,
            "parameter_size_mb": param_size / (1024 * 1024),
            "model_size_estimate_mb": param_size / (1024 * 1024) * 4  # Rough estimate including gradients
        }
        
        if self.device.type == 'cuda':
            device_id = self.device.index if self.device.index is not None else 0
            memory_info.update({
                "gpu_memory_allocated_mb": torch.cuda.memory_allocated(device_id) / (1024 * 1024),
                "gpu_memory_cached_mb": torch.cuda.memory_reserved(device_id) / (1024 * 1024),
                "gpu_memory_total_mb": torch.cuda.get_device_properties(device_id).total_memory / (1024 * 1024)
            })
        
        return memory_info

# Create a global instance
embedding_service = EmbeddingService()
