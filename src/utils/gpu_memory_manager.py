"""
GPU Memory Management Utility
Handles VRAM cleanup, monitoring, and optimization for LLM operations
"""

import gc
import time
import psutil
from typing import Dict, Any, Optional, Callable
from loguru import logger
from contextlib import contextmanager
from functools import wraps

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available - GPU memory management disabled")

try:
    import nvidia_ml_py3 as nvml
    nvml.nvmlInit()
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    logger.warning("nvidia-ml-py3 not available - GPU monitoring limited")


class GPUMemoryManager:
    """Manages GPU memory allocation, cleanup, and monitoring"""
    
    def __init__(self, device_id: int = 0, memory_threshold: float = 0.9):
        """
        Initialize GPU memory manager
        
        Args:
            device_id: CUDA device ID to manage
            memory_threshold: Memory usage threshold (0.0-1.0) to trigger cleanup
        """
        self.device_id = device_id
        self.memory_threshold = memory_threshold
        self.torch_available = TORCH_AVAILABLE
        self.nvml_available = NVML_AVAILABLE
        
        if self.torch_available:
            self.device = torch.device(f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu')
            self.is_cuda = torch.cuda.is_available()
        else:
            self.device = None
            self.is_cuda = False
        
        logger.info(f"GPU Memory Manager initialized - Device: {self.device}, CUDA: {self.is_cuda}")
    
    def get_gpu_memory_info(self) -> Dict[str, Any]:
        """Get detailed GPU memory information"""
        info = {
            "cuda_available": self.is_cuda,
            "device": str(self.device) if self.device else "CPU",
            "memory_allocated": 0,
            "memory_reserved": 0,
            "memory_free": 0,
            "memory_total": 0,
            "memory_usage_percent": 0.0,
            "gpu_utilization": 0.0
        }
        
        if not self.is_cuda:
            return info
        
        try:
            # PyTorch memory stats
            if self.torch_available:
                info["memory_allocated"] = torch.cuda.memory_allocated(self.device_id) / 1024**3  # GB
                info["memory_reserved"] = torch.cuda.memory_reserved(self.device_id) / 1024**3   # GB
                info["memory_free"] = (torch.cuda.get_device_properties(self.device_id).total_memory - 
                                     torch.cuda.memory_allocated(self.device_id)) / 1024**3  # GB
            
            # NVML stats (more detailed)
            if self.nvml_available:
                handle = nvml.nvmlDeviceGetHandleByIndex(self.device_id)
                mem_info = nvml.nvmlDeviceGetMemoryInfo(handle)
                utilization = nvml.nvmlDeviceGetUtilizationRates(handle)
                
                info["memory_total"] = mem_info.total / 1024**3  # GB
                info["memory_free"] = mem_info.free / 1024**3    # GB
                info["memory_usage_percent"] = (mem_info.used / mem_info.total) * 100
                info["gpu_utilization"] = utilization.gpu
            
        except Exception as e:
            logger.warning(f"Failed to get GPU memory info: {e}")
        
        return info
    
    def clear_gpu_memory(self, force: bool = False) -> bool:
        """
        Clear GPU memory caches and perform garbage collection
        
        Args:
            force: Force aggressive cleanup even if memory usage is low
            
        Returns:
            bool: True if cleanup was performed
        """
        if not self.is_cuda:
            logger.debug("CUDA not available - skipping GPU memory cleanup")
            return False
        
        try:
            # Get memory info before cleanup
            before = self.get_gpu_memory_info()
            
            # Check if cleanup is needed
            if not force and before["memory_usage_percent"] < (self.memory_threshold * 100):
                logger.debug(f"GPU memory usage ({before['memory_usage_percent']:.1f}%) below threshold - skipping cleanup")
                return False
            
            logger.info(f"🧹 Clearing GPU memory - Current usage: {before['memory_usage_percent']:.1f}%")
            
            # Clear PyTorch caches
            if self.torch_available:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Force garbage collection
            gc.collect()
            
            # Wait a moment for cleanup to complete
            time.sleep(0.5)
            
            # Get memory info after cleanup
            after = self.get_gpu_memory_info()
            freed_gb = before.get("memory_allocated", 0) - after.get("memory_allocated", 0)
            
            logger.info(f"✅ GPU memory cleanup completed - Freed: {freed_gb:.2f}GB, "
                       f"Usage: {before['memory_usage_percent']:.1f}% → {after['memory_usage_percent']:.1f}%")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to clear GPU memory: {e}")
            return False
    
    def monitor_memory_usage(self) -> Dict[str, Any]:
        """Monitor current memory usage and system resources"""
        info = self.get_gpu_memory_info()
        
        # Add CPU and system memory info
        info.update({
            "cpu_percent": psutil.cpu_percent(interval=1),
            "system_memory_percent": psutil.virtual_memory().percent,
            "system_memory_available_gb": psutil.virtual_memory().available / 1024**3
        })
        
        return info
    
    def check_memory_health(self) -> Dict[str, Any]:
        """Check memory health and recommend actions"""
        info = self.monitor_memory_usage()
        
        health = {
            "status": "healthy",
            "recommendations": [],
            "warnings": [],
            "memory_info": info
        }
        
        # Check GPU memory
        if info["memory_usage_percent"] > 85:
            health["status"] = "critical"
            health["warnings"].append(f"GPU memory usage very high: {info['memory_usage_percent']:.1f}%")
            health["recommendations"].append("Clear GPU cache immediately")
        elif info["memory_usage_percent"] > 70:
            health["status"] = "warning"
            health["warnings"].append(f"GPU memory usage high: {info['memory_usage_percent']:.1f}%")
            health["recommendations"].append("Consider clearing GPU cache")
        
        # Check system memory
        if info["system_memory_percent"] > 85:
            health["warnings"].append(f"System memory usage high: {info['system_memory_percent']:.1f}%")
            health["recommendations"].append("Close unnecessary applications")
        
        # Check CPU usage
        if info["cpu_percent"] > 80:
            health["warnings"].append(f"CPU usage high: {info['cpu_percent']:.1f}%")
            health["recommendations"].append("Model may be running on CPU instead of GPU")
        
        return health
    
    @contextmanager
    def memory_context(self, cleanup_before: bool = True, cleanup_after: bool = True):
        """Context manager for automatic memory management"""
        try:
            if cleanup_before:
                self.clear_gpu_memory()
            
            yield self
            
        finally:
            if cleanup_after:
                self.clear_gpu_memory()
    
    def auto_cleanup_decorator(self, cleanup_before: bool = True, cleanup_after: bool = True):
        """Decorator for automatic memory cleanup around function calls"""
        def decorator(func: Callable):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                try:
                    if cleanup_before:
                        self.clear_gpu_memory()
                    
                    result = await func(*args, **kwargs)
                    return result
                    
                finally:
                    if cleanup_after:
                        self.clear_gpu_memory()
            
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                try:
                    if cleanup_before:
                        self.clear_gpu_memory()
                    
                    result = func(*args, **kwargs)
                    return result
                    
                finally:
                    if cleanup_after:
                        self.clear_gpu_memory()
            
            # Return appropriate wrapper based on function type
            import asyncio
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            else:
                return sync_wrapper
        
        return decorator
    
    def clear_ollama_vram_cache(self) -> Dict[str, Any]:
        """Clear Ollama's VRAM cache to free up GPU memory"""
        result = {
            "ollama_cache_cleared": False,
            "memory_freed": 0.0,
            "error": None
        }
        
        try:
            import requests
            import subprocess
            
            logger.info("🧹 Clearing Ollama VRAM cache...")
            
            # Method 1: Try to unload all models via Ollama API
            try:
                # Get list of loaded models
                response = requests.get("http://localhost:11434/api/ps", timeout=5)
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    
                    for model in models:
                        model_name = model.get("name", "")
                        if model_name:
                            # Unload each model
                            unload_response = requests.post(
                                "http://localhost:11434/api/generate",
                                json={
                                    "model": model_name,
                                    "keep_alive": 0  # Unload immediately
                                },
                                timeout=10
                            )
                            logger.info(f"Unloaded Ollama model: {model_name}")
                    
                    result["ollama_cache_cleared"] = True
                    logger.info("✅ Ollama models unloaded successfully")
                
            except requests.exceptions.RequestException:
                logger.warning("Ollama API not available for model unloading")
            
            # Method 2: Try to restart Ollama service (Windows)
            try:
                if not result["ollama_cache_cleared"]:
                    logger.info("Attempting to restart Ollama service...")
                    subprocess.run(["taskkill", "/F", "/IM", "ollama.exe"], 
                                 capture_output=True, timeout=10)
                    time.sleep(2)
                    subprocess.Popen(["ollama", "serve"], 
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                    time.sleep(3)
                    result["ollama_cache_cleared"] = True
                    logger.info("✅ Ollama service restarted")
                    
            except Exception as restart_e:
                logger.warning(f"Could not restart Ollama service: {restart_e}")
            
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"Failed to clear Ollama VRAM cache: {e}")
        
        return result
    
    def clear_pytorch_cache(self) -> Dict[str, Any]:
        """Clear PyTorch VRAM cache"""
        result = {
            "pytorch_cache_cleared": False,
            "memory_freed": 0.0,
            "error": None
        }
        
        try:
            if torch.cuda.is_available():
                memory_before = torch.cuda.memory_allocated(self.device) / 1024**3
                
                # Clear PyTorch cache
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                
                # Force garbage collection
                import gc
                gc.collect()
                
                memory_after = torch.cuda.memory_allocated(self.device) / 1024**3
                result["memory_freed"] = memory_before - memory_after
                result["pytorch_cache_cleared"] = True
                
                logger.info(f"✅ PyTorch cache cleared - Freed: {result['memory_freed']:.2f}GB")
                
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"Failed to clear PyTorch cache: {e}")
        
        return result
    
    def clear_transformers_cache(self) -> Dict[str, Any]:
        """Clear Hugging Face Transformers cache"""
        result = {
            "transformers_cache_cleared": False,
            "models_cleared": 0,
            "error": None
        }
        
        try:
            # Clear model registry if available
            try:
                from transformers import AutoModel, AutoTokenizer
                import gc
                
                # Force cleanup of any cached models
                if hasattr(AutoModel, '_modules'):
                    AutoModel._modules.clear()
                if hasattr(AutoTokenizer, '_modules'):
                    AutoTokenizer._modules.clear()
                
                # Clear sentence transformers cache
                try:
                    from sentence_transformers import SentenceTransformer
                    # Clear any cached models
                    gc.collect()
                    
                except ImportError:
                    pass
                
                result["transformers_cache_cleared"] = True
                logger.info("✅ Transformers cache cleared")
                
            except Exception as e:
                logger.warning(f"Could not clear transformers cache: {e}")
            
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"Failed to clear transformers cache: {e}")
        
        return result
    
    def comprehensive_vram_cleanup(self) -> Dict[str, Any]:
        """Perform comprehensive VRAM cleanup for maximum memory availability"""
        logger.info("🚀 Starting comprehensive VRAM cleanup...")
        
        cleanup_results = {
            "total_memory_freed": 0.0,
            "cleanup_steps": [],
            "success": False
        }
        
        try:
            # Step 1: Get initial memory state
            initial_memory = self.get_gpu_memory_info()
            logger.info(f"Initial VRAM usage: {initial_memory['memory_usage_percent']:.1f}% "
                       f"({initial_memory.get('memory_allocated', 0):.2f}GB / {initial_memory['memory_total']:.2f}GB)")
            
            # Step 2: Clear Ollama VRAM cache
            ollama_result = self.clear_ollama_vram_cache()
            cleanup_results["cleanup_steps"].append(("ollama", ollama_result))
            
            # Step 3: Clear PyTorch cache
            pytorch_result = self.clear_pytorch_cache()
            cleanup_results["cleanup_steps"].append(("pytorch", pytorch_result))
            cleanup_results["total_memory_freed"] += pytorch_result.get("memory_freed", 0)
            
            # Step 4: Clear Transformers cache
            transformers_result = self.clear_transformers_cache()
            cleanup_results["cleanup_steps"].append(("transformers", transformers_result))
            
            # Step 5: Force GPU memory cleanup
            gpu_cleanup_result = self.clear_gpu_memory(force=True)
            cleanup_results["cleanup_steps"].append(("gpu_cleanup", gpu_cleanup_result))
            
            # Step 6: Get final memory state
            final_memory = self.get_gpu_memory_info()
            # Calculate freed memory based on allocated memory
            initial_allocated = initial_memory.get('memory_allocated', 0)
            final_allocated = final_memory.get('memory_allocated', 0)
            total_freed = initial_allocated - final_allocated
            cleanup_results["total_memory_freed"] = max(total_freed, cleanup_results["total_memory_freed"])
            
            logger.info(f"🎉 Comprehensive VRAM cleanup completed!")
            logger.info(f"Memory freed: {cleanup_results['total_memory_freed']:.2f}GB")
            logger.info(f"Final VRAM usage: {final_memory['memory_usage_percent']:.1f}% "
                       f"({final_memory.get('memory_allocated', 0):.2f}GB / {final_memory['memory_total']:.2f}GB)")
            
            cleanup_results["success"] = True
            
        except Exception as e:
            logger.error(f"Comprehensive VRAM cleanup failed: {e}")
            cleanup_results["error"] = str(e)
        
        return cleanup_results
    
    def optimize_for_lightrag(self) -> Dict[str, Any]:
        """Optimize GPU memory specifically for LightRAG operations"""
        logger.info("🎯 Optimizing GPU memory for LightRAG...")
        
        optimization_results = {
            "optimization_successful": False,
            "available_vram_gb": 0.0,
            "recommended_batch_size": 1,
            "error": None
        }
        
        try:
            # Perform comprehensive cleanup first
            cleanup_results = self.comprehensive_vram_cleanup()
            
            # Check available memory
            memory_info = self.get_gpu_memory_info()
            available_vram = memory_info['memory_total'] - memory_info.get('memory_allocated', 0)
            optimization_results["available_vram_gb"] = available_vram
            
            # Calculate optimal batch size based on available VRAM
            # Assume ~500MB per document for embedding + graph operations
            if available_vram >= 10.0:  # 10GB+ available
                optimization_results["recommended_batch_size"] = 8
            elif available_vram >= 6.0:   # 6-10GB available
                optimization_results["recommended_batch_size"] = 4
            elif available_vram >= 3.0:   # 3-6GB available
                optimization_results["recommended_batch_size"] = 2
            else:  # Less than 3GB available
                optimization_results["recommended_batch_size"] = 1
            
            # Set environment variables for optimal GPU usage
            import os
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
            os.environ["CUDA_LAUNCH_BLOCKING"] = "0"  # Allow async CUDA operations
            
            logger.info(f"✅ GPU optimization complete:")
            logger.info(f"   Available VRAM: {available_vram:.2f}GB")
            logger.info(f"   Recommended batch size: {optimization_results['recommended_batch_size']}")
            
            optimization_results["optimization_successful"] = True
            
        except Exception as e:
            optimization_results["error"] = str(e)
            logger.error(f"GPU optimization failed: {e}")
        
        return optimization_results


# Global GPU memory manager instance
_gpu_manager: Optional[GPUMemoryManager] = None


def get_gpu_manager(device_id: int = 0, memory_threshold: float = 0.9) -> GPUMemoryManager:
    """Get or create global GPU memory manager instance"""
    global _gpu_manager
    
    if _gpu_manager is None:
        _gpu_manager = GPUMemoryManager(device_id=device_id, memory_threshold=memory_threshold)
    
    return _gpu_manager


def clear_gpu_memory(force: bool = False) -> bool:
    """Quick function to clear GPU memory"""
    manager = get_gpu_manager()
    return manager.clear_gpu_memory(force=force)


def get_memory_info() -> Dict[str, Any]:
    """Quick function to get memory information"""
    manager = get_gpu_manager()
    return manager.get_gpu_memory_info()


def monitor_memory() -> Dict[str, Any]:
    """Quick function to monitor memory usage"""
    manager = get_gpu_manager()
    return manager.monitor_memory_usage()


def check_memory_health() -> Dict[str, Any]:
    """Quick function to check memory health"""
    manager = get_gpu_manager()
    return manager.check_memory_health()


# Convenience decorators
def auto_cleanup(cleanup_before: bool = True, cleanup_after: bool = True):
    """Decorator for automatic GPU memory cleanup"""
    manager = get_gpu_manager()
    return manager.auto_cleanup_decorator(cleanup_before=cleanup_before, cleanup_after=cleanup_after)


@contextmanager
def memory_context(cleanup_before: bool = True, cleanup_after: bool = True):
    """Context manager for automatic memory management"""
    manager = get_gpu_manager()
    with manager.memory_context(cleanup_before=cleanup_before, cleanup_after=cleanup_after):
        yield manager 