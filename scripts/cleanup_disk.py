#!/usr/bin/env python3
"""
Disk cleanup script for freeing space before training.
Safely removes unnecessary files and caches.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def get_disk_usage():
    """Get current disk usage."""
    total, used, free = shutil.disk_usage("/")
    return {
        "total_gb": total / (1024**3),
        "used_gb": used / (1024**3),
        "free_gb": free / (1024**3),
        "used_percent": (used / total) * 100
    }


def clean_directory(path, description):
    """Clean a directory and report space saved."""
    if not Path(path).exists():
        return 0
    
    try:
        # Get size before
        result = subprocess.run(['du', '-sb', path], capture_output=True, text=True)
        size_before = int(result.stdout.split()[0]) if result.returncode == 0 else 0
        
        # Clean directory
        if Path(path).is_dir():
            shutil.rmtree(path)
            Path(path).mkdir(parents=True, exist_ok=True)
        
        # Get size after
        result = subprocess.run(['du', '-sb', path], capture_output=True, text=True)
        size_after = int(result.stdout.split()[0]) if result.returncode == 0 else 0
        
        saved = (size_before - size_after) / (1024**3)
        if saved > 0.01:  # Only report if > 10MB saved
            print(f"  ✅ {description}: {saved:.2f} GB freed")
        
        return saved
    except Exception as e:
        print(f"  ❌ Error cleaning {description}: {e}")
        return 0


def clean_cache_files():
    """Clean various cache directories."""
    total_saved = 0
    
    print("\n🧹 Cleaning cache directories...")
    
    # HuggingFace cache
    hf_cache = Path.home() / ".cache" / "huggingface"
    if hf_cache.exists():
        # Clean incomplete downloads
        incomplete_files = list(hf_cache.rglob("*.incomplete"))
        if incomplete_files:
            for f in incomplete_files:
                try:
                    f.unlink()
                except:
                    pass
            print(f"  ✅ Removed {len(incomplete_files)} incomplete downloads")
        
        # Clean old cached models (keep only recent ones)
        hub_cache = hf_cache / "hub"
        if hub_cache.exists():
            model_dirs = [d for d in hub_cache.iterdir() if d.is_dir() and d.name.startswith("models--")]
            if len(model_dirs) > 5:  # Keep only 5 most recent
                model_dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                for old_dir in model_dirs[5:]:
                    total_saved += clean_directory(str(old_dir), f"Old model cache: {old_dir.name}")
    
    # Python cache
    total_saved += clean_directory(Path.home() / ".cache" / "pip", "Pip cache")
    
    # Wandb cache
    project_dir = Path(__file__).resolve().parents[3]
    total_saved += clean_directory(project_dir / "wandb", "W&B logs")
    
    # Temporary training outputs
    total_saved += clean_directory("/tmp/hf_cache", "Temp HF cache")
    total_saved += clean_directory("/tmp/transformers_cache", "Temp transformers cache")
    
    return total_saved


def clean_project_files():
    """Clean project-specific files."""
    total_saved = 0
    project_dir = Path(__file__).resolve().parents[3]
    
    print("\n🗂️  Cleaning project files...")
    
    # Old checkpoints
    checkpoint_dirs = list(project_dir.rglob("checkpoint-*"))
    for checkpoint_dir in checkpoint_dirs:
        if checkpoint_dir.is_dir():
            total_saved += clean_directory(str(checkpoint_dir), f"Checkpoint: {checkpoint_dir.name}")
    
    # Large log files
    large_logs = []
    for log_file in project_dir.rglob("*.log"):
        if log_file.stat().st_size > 10 * 1024 * 1024:  # > 10MB
            large_logs.append(log_file)
    
    if large_logs:
        for log_file in large_logs:
            try:
                size_mb = log_file.stat().st_size / (1024 * 1024)
                log_file.unlink()
                total_saved += size_mb / 1024
                print(f"  ✅ Removed large log: {log_file.name} ({size_mb:.1f} MB)")
            except:
                pass
    
    # Temporary outputs
    temp_dirs = ["outputs", "runs", ".pytest_cache", "__pycache__"]
    for temp_dir in temp_dirs:
        temp_path = project_dir / temp_dir
        if temp_path.exists():
            total_saved += clean_directory(str(temp_path), f"Temp directory: {temp_dir}")
    
    return total_saved


def clean_system_logs():
    """Clean system logs (requires sudo)."""
    print("\n📋 Cleaning system logs...")
    try:
        # Clear journal logs
        result = subprocess.run(['sudo', 'journalctl', '--vacuum-size=100M'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("  ✅ Cleaned system journal logs")
        
        # Clean apt cache
        result = subprocess.run(['sudo', 'apt', 'clean'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            print("  ✅ Cleaned apt package cache")
            
    except Exception as e:
        print(f"  ⚠️  System cleanup requires sudo: {e}")


def main():
    """Main cleanup function."""
    print("🧹 Disk Cleanup for Gemma-3-1b Training")
    print("=" * 50)
    
    # Check initial disk usage
    initial_usage = get_disk_usage()
    print(f"Initial disk usage: {initial_usage['used_percent']:.1f}% "
          f"({initial_usage['free_gb']:.1f} GB free)")
    
    if initial_usage['free_gb'] > 5.0:
        print("✅ Sufficient disk space available")
        response = input("Continue cleanup anyway? [y/N]: ").strip().lower()
        if response not in ["y", "yes"]:
            return 0
    else:
        print("⚠️  Low disk space - cleanup recommended")
    
    print("\n🚀 Starting cleanup...")
    
    # Perform cleanup
    total_saved = 0
    total_saved += clean_cache_files()
    total_saved += clean_project_files()
    
    # Optional system cleanup
    response = input("\nClean system logs and apt cache? (requires sudo) [y/N]: ").strip().lower()
    if response in ["y", "yes"]:
        clean_system_logs()
    
    # Check final disk usage
    final_usage = get_disk_usage()
    space_freed = final_usage['free_gb'] - initial_usage['free_gb']
    
    print("\n" + "=" * 50)
    print("🎉 CLEANUP COMPLETE")
    print("=" * 50)
    print(f"Space freed: {space_freed:.2f} GB")
    print(f"Free space: {initial_usage['free_gb']:.1f} GB → {final_usage['free_gb']:.1f} GB")
    print(f"Disk usage: {initial_usage['used_percent']:.1f}% → {final_usage['used_percent']:.1f}%")
    
    if final_usage['free_gb'] > 2.0:
        print("\n✅ Ready for training!")
        print("Use: python3 gemma3_1b_finetuning/gemma1b_model/scripts/launch_no_disk.py")
    else:
        print(f"\n⚠️  Still only {final_usage['free_gb']:.1f} GB free")
        print("Consider removing additional files or using external storage")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())