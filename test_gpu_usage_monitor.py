#!/usr/bin/env python3
"""
GPU Usage Monitor for Report Generation
======================================

This script monitors GPU usage while report generation happens through the frontend.
It helps identify if models are running on GPU vs CPU.
"""

import subprocess
import time
import logging
import threading
import signal
import sys
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GPUMonitor:
    def __init__(self, interval=2):
        self.interval = interval
        self.monitoring = False
        self.peak_usage = 0
        self.peak_memory = 0
        self.samples = []
        
    def start_monitoring(self):
        """Start monitoring GPU usage"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        logger.info("🔍 GPU monitoring started...")
        
    def stop_monitoring(self):
        """Stop monitoring and return results"""
        self.monitoring = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join()
        
        logger.info("📊 GPU Monitoring Results:")
        logger.info(f"  Peak GPU Usage: {self.peak_usage}%")
        logger.info(f"  Peak Memory: {self.peak_memory}MB")
        logger.info(f"  Total Samples: {len(self.samples)}")
        
        # Analyze the results
        if self.peak_usage > 50:
            logger.info("✅ High GPU usage detected - models likely running on GPU")
        elif self.peak_usage > 10:
            logger.info("⚠️ Moderate GPU usage - some GPU activity detected")
        else:
            logger.warning("❌ Low GPU usage - possible CPU fallback")
            
        return {
            'peak_usage': self.peak_usage,
            'peak_memory': self.peak_memory,
            'samples': self.samples
        }
        
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.monitoring:
            try:
                # Run nvidia-smi to get current stats
                result = subprocess.run([
                    'nvidia-smi', 
                    '--query-gpu=utilization.gpu,memory.used,memory.total',
                    '--format=csv,noheader,nounits'
                ], capture_output=True, text=True, timeout=5)
                
                if result.returncode == 0:
                    line = result.stdout.strip()
                    if line:
                        parts = line.split(', ')
                        if len(parts) >= 3:
                            gpu_util = int(parts[0])
                            memory_used = int(parts[1])
                            memory_total = int(parts[2])
                            
                            # Update peaks
                            self.peak_usage = max(self.peak_usage, gpu_util)
                            self.peak_memory = max(self.peak_memory, memory_used)
                            
                            # Store sample
                            sample = {
                                'timestamp': datetime.now().isoformat(),
                                'gpu_usage': gpu_util,
                                'memory_used': memory_used,
                                'memory_total': memory_total
                            }
                            self.samples.append(sample)
                            
                            # Log significant changes
                            if gpu_util > 20:
                                logger.info(f"🔥 GPU Active: {gpu_util}% usage, {memory_used}MB memory")
                            elif len(self.samples) % 15 == 0:  # Log every 30 seconds
                                logger.info(f"📊 GPU Status: {gpu_util}% usage, {memory_used}MB memory")
                                
            except Exception as e:
                logger.debug(f"Error monitoring GPU: {e}")
                
            time.sleep(self.interval)

def monitor_report_generation():
    """Monitor GPU during report generation"""
    logger.info("🚀 Starting GPU Usage Monitor for Report Generation")
    logger.info("=" * 60)
    logger.info("This script will monitor GPU usage while you generate reports.")
    logger.info("Please:")
    logger.info("1. Make sure both backend and frontend are running")
    logger.info("2. Go to the frontend and generate a pre-consultation report")
    logger.info("3. Press Ctrl+C when the report generation is complete")
    logger.info("=" * 60)
    
    monitor = GPUMonitor(interval=1)  # Monitor every second
    
    def signal_handler(sig, frame):
        logger.info("\n🛑 Stopping monitoring...")
        monitor.stop_monitoring()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        monitor.start_monitoring()
        
        # Keep the main thread alive
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("\n🛑 Monitoring stopped by user")
        monitor.stop_monitoring()

def check_initial_gpu_status():
    """Check current GPU status"""
    logger.info("📊 Current GPU Status:")
    
    try:
        result = subprocess.run([
            'nvidia-smi', 
            '--query-gpu=name,memory.used,memory.total,utilization.gpu',
            '--format=csv,noheader'
        ], capture_output=True, text=True, timeout=5)
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            for i, line in enumerate(lines):
                parts = line.split(', ')
                if len(parts) >= 4:
                    name = parts[0]
                    memory_used = parts[1]
                    memory_total = parts[2]
                    gpu_util = parts[3]
                    
                    logger.info(f"  GPU {i}: {name}")
                    logger.info(f"    Memory: {memory_used} / {memory_total}")
                    logger.info(f"    Utilization: {gpu_util}")
        else:
            logger.error("❌ Failed to get GPU status")
            
    except Exception as e:
        logger.error(f"❌ Error checking GPU status: {e}")

if __name__ == "__main__":
    print("\n" + "="*60)
    print("    GPU USAGE MONITOR FOR REPORT GENERATION")
    print("="*60)
    
    # Check initial status
    check_initial_gpu_status()
    
    print("\n" + "-"*60)
    print("INSTRUCTIONS:")
    print("1. Keep this script running")
    print("2. Open your browser and go to the frontend")
    print("3. Generate a pre-consultation report for any patient")
    print("4. Watch the GPU usage in this terminal")
    print("5. Press Ctrl+C when report generation is complete")
    print("-"*60 + "\n")
    
    # Start monitoring
    monitor_report_generation() 