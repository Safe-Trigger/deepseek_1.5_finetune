#!/usr/bin/env python3
"""
GPU Memory Monitor - Check GPU usage and when it's safe to start training.
"""

import time
import subprocess
import sys
from datetime import datetime

def get_gpu_info():
    """Get GPU memory information."""
    try:
        # Run nvidia-smi command
        result = subprocess.run([
            'nvidia-smi', 
            '--query-gpu=memory.used,memory.total,memory.free',
            '--format=csv,noheader,nounits'
        ], capture_output=True, text=True, check=True)
        
        memory_info = result.stdout.strip().split(',')
        used_mb = int(memory_info[0].strip())
        total_mb = int(memory_info[1].strip())
        free_mb = int(memory_info[2].strip())
        
        return {
            'used_gb': used_mb / 1024,
            'total_gb': total_mb / 1024,
            'free_gb': free_mb / 1024,
            'usage_percent': (used_mb / total_mb) * 100
        }
    except Exception as e:
        print(f"Error getting GPU info: {e}")
        return None

def get_gpu_processes():
    """Get list of processes using GPU."""
    try:
        result = subprocess.run([
            'nvidia-smi', 
            '--query-compute-apps=pid,process_name,used_memory',
            '--format=csv,noheader,nounits'
        ], capture_output=True, text=True, check=True)
        
        processes = []
        for line in result.stdout.strip().split('\n'):
            if line.strip():
                parts = line.split(',')
                if len(parts) >= 3:
                    pid = parts[0].strip()
                    name = parts[1].strip()
                    memory_mb = parts[2].strip()
                    try:
                        memory_gb = int(memory_mb) / 1024
                        processes.append({
                            'pid': pid,
                            'name': name,
                            'memory_gb': memory_gb
                        })
                    except ValueError:
                        continue
        return processes
    except Exception as e:
        print(f"Error getting GPU processes: {e}")
        return []

def monitor_gpu(interval=10, threshold_gb=20.0):
    """Monitor GPU usage and alert when memory is available."""
    print("🔍 GPU Memory Monitor")
    print("=" * 50)
    print(f"Monitoring every {interval} seconds...")
    print(f"Will alert when >{threshold_gb:.1f} GB is free")
    print("Press Ctrl+C to stop monitoring")
    print()
    
    try:
        while True:
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            # Get GPU info
            gpu_info = get_gpu_info()
            if gpu_info:
                print(f"[{timestamp}] GPU Memory:")
                print(f"  Used: {gpu_info['used_gb']:.1f} GB ({gpu_info['usage_percent']:.1f}%)")
                print(f"  Free: {gpu_info['free_gb']:.1f} GB")
                print(f"  Total: {gpu_info['total_gb']:.1f} GB")
                
                # Check if enough memory is available
                if gpu_info['free_gb'] >= threshold_gb:
                    print()
                    print("🎉 SUFFICIENT MEMORY AVAILABLE!")
                    print(f"✅ {gpu_info['free_gb']:.1f} GB free (>{threshold_gb:.1f} GB threshold)")
                    print()
                    print("You can now start Gemma-3-1b training with:")
                    print("  cd /home/pa-llm/pa-llm/deepseek_1.5_finetune")
                    print("  source .venv/bin/activate")
                    print("  python3 gemma3_1b_finetuning/gemma1b_model/scripts/launch_minimal.py")
                    print()
                    print("Or for full training:")
                    print("  python3 gemma3_1b_finetuning/gemma1b_model/scripts/launch_training.py --preset full")
                    break
                
                # Get active processes
                processes = get_gpu_processes()
                if processes:
                    print(f"  Active processes ({len(processes)}):")
                    for proc in processes:
                        print(f"    PID {proc['pid']}: {proc['name']} ({proc['memory_gb']:.1f} GB)")
                else:
                    print("  No GPU processes detected")
            else:
                print(f"[{timestamp}] Unable to get GPU information")
            
            print("-" * 30)
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\n⏹️  Monitoring stopped by user")
        return 0

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Monitor GPU memory usage")
    parser.add_argument("--interval", type=int, default=10, 
                       help="Check interval in seconds (default: 10)")
    parser.add_argument("--threshold", type=float, default=20.0,
                       help="Free memory threshold in GB (default: 20.0)")
    
    args = parser.parse_args()
    
    sys.exit(monitor_gpu(args.interval, args.threshold))