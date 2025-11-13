#!/usr/bin/env python3
"""Test the Method 3 post-processing function to ensure it handles various model outputs correctly."""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(PROJECT_ROOT))

from method3_finetuning.scripts.evaluate_method3 import post_process_output

def test_post_processing():
    """Test various model output formats to ensure proper cleaning."""
    
    test_cases = [
        # Basic case - should return as is
        ("My name is [NAME] and I live at [ADDRESS].", 
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # With thinking tags
        ("<think>I need to anonymize the name and address</think>My name is [NAME] and I live at [ADDRESS].", 
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # With Anonymized: prefix
        ("Anonymized: My name is [NAME] and I live at [ADDRESS].", 
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # Complex case with both thinking and prefix
        ("<think>This contains PII</think>Anonymized: My name is [NAME] and I live at [ADDRESS].", 
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # With reasoning after </think>
        ("Some text <think>reasoning here</think>Final answer: My name is [NAME] and I live at [ADDRESS].", 
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # Multi-line with reasoning
        ("Here is the anonymized version:\nMy name is [NAME] and I live at [ADDRESS].\nThis removes the PII.", 
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # With AI disclaimer
        ("As an AI, I can help anonymize this: My name is [NAME] and I live at [ADDRESS].", 
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # Edge case - only thinking
        ("<think>This is only thinking</think>", 
         ""),
        
        # Multiple sentences - extract middle one
        ("This is some intro text. My name is [NAME] and I live at [ADDRESS]. This is extra text.",
         "My name is [NAME] and I live at [ADDRESS]."),
        
        # With EOS tokens
        ("My name is [NAME] and I live at [ADDRESS].</s>",
         "My name is [NAME] and I live at [ADDRESS]."),
    ]
    
    print("Testing Method 3 post-processing function...")
    print("="*60)
    
    passed = 0
    failed = 0
    
    for i, (input_text, expected_output) in enumerate(test_cases, 1):
        result = post_process_output(input_text)
        success = result.strip() == expected_output.strip()
        
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"Test {i}: {status}")
        print(f"Input:    {input_text!r}")
        print(f"Expected: {expected_output!r}")
        print(f"Got:      {result!r}")
        
        if success:
            passed += 1
        else:
            failed += 1
        print("-" * 60)
    
    print(f"\nSummary: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed! Post-processing function is working correctly.")
    else:
        print("⚠️  Some tests failed. Post-processing needs adjustment.")
    
    return failed == 0

if __name__ == "__main__":
    success = test_post_processing()
    sys.exit(0 if success else 1)