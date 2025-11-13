#!/usr/bin/env python3
"""
Reprocess Method 3 predictions.csv to extract content after </think> tag.
This script updates the existing predictions with a new processed_output column.
"""

import argparse
import csv
import logging
import re
from pathlib import Path

LOGGER = logging.getLogger("reprocess_predictions")

def configure_logging(level: str = "INFO") -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(levelname)s: %(message)s"
    )

def extract_after_think_tag(text: str) -> str:
    """
    Extract everything after the </think> tag from model output.
    If no </think> tag is found, return the original text.
    
    Args:
        text: Model output text
        
    Returns:
        Text after </think> tag, or original text if no tag found
    """
    if not text:
        return ""
    
    # Look for </think> tag (case insensitive)
    match = re.search(r'</think>\s*', text, re.IGNORECASE)
    if match:
        # Return everything after the </think> tag
        after_think = text[match.end():]
        return after_think.strip()
    
    # If no </think> tag found, return original text
    return text.strip()

def reprocess_predictions_csv(input_path: Path, output_path: Path = None) -> None:
    """
    Reprocess predictions CSV to add processed_output column.
    
    Args:
        input_path: Path to input predictions.csv
        output_path: Path to output CSV (if None, overwrites input)
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    if output_path is None:
        output_path = input_path
    
    LOGGER.info(f"Reading predictions from: {input_path}")
    
    # Read the CSV file
    rows = []
    fieldnames = None
    
    with input_path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames) if reader.fieldnames else []
        
        if not fieldnames:
            raise ValueError("CSV file has no headers")
        
        if 'model_output' not in fieldnames:
            raise ValueError("CSV file missing 'model_output' column")
        
        # Update processed_output column (replace if exists, add if not)
        if 'processed_output' not in fieldnames:
            fieldnames.append('processed_output')
        
        for row in reader:
            # Filter out any None keys that might exist
            clean_row = {k: v for k, v in row.items() if k is not None}
            
            # Ensure all fieldnames are present in the row
            for field in fieldnames:
                if field not in clean_row:
                    clean_row[field] = ''
            
            model_output = clean_row.get('model_output', '')
            processed_output = extract_after_think_tag(model_output)
            clean_row['processed_output'] = processed_output
            rows.append(clean_row)
    
    LOGGER.info(f"Processed {len(rows)} rows")
    
    # Write updated CSV
    LOGGER.info(f"Writing updated predictions to: {output_path}")
    
    with output_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    # Show some examples
    LOGGER.info("Examples of processing:")
    for i, row in enumerate(rows[:3]):
        original = row.get('model_output', '')[:100] + "..." if len(row.get('model_output', '')) > 100 else row.get('model_output', '')
        processed = row.get('processed_output', '')[:100] + "..." if len(row.get('processed_output', '')) > 100 else row.get('processed_output', '')
        LOGGER.info(f"Row {i+1}:")
        LOGGER.info(f"  Original: {original}")
        LOGGER.info(f"  Processed: {processed}")
        LOGGER.info("")

def analyze_think_tag_usage(csv_path: Path) -> None:
    """
    Analyze how many predictions contain </think> tags.
    
    Args:
        csv_path: Path to predictions CSV
    """
    if not csv_path.exists():
        LOGGER.error(f"File not found: {csv_path}")
        return
    
    total_rows = 0
    with_think_tag = 0
    without_think_tag = 0
    
    with csv_path.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row in reader:
            total_rows += 1
            model_output = row.get('model_output', '')
            
            if re.search(r'</think>', model_output, re.IGNORECASE):
                with_think_tag += 1
            else:
                without_think_tag += 1
    
    LOGGER.info("Think tag analysis:")
    LOGGER.info(f"  Total rows: {total_rows}")
    LOGGER.info(f"  With </think> tag: {with_think_tag} ({with_think_tag/total_rows*100:.1f}%)")
    LOGGER.info(f"  Without </think> tag: {without_think_tag} ({without_think_tag/total_rows*100:.1f}%)")

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                       help="Input predictions.csv file")
    parser.add_argument("--output", type=Path, default=None,
                       help="Output CSV file (default: overwrite input)")
    parser.add_argument("--analyze-only", action="store_true",
                       help="Only analyze think tag usage, don't process")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    args = parser.parse_args()
    configure_logging(args.log_level)
    
    if args.analyze_only:
        analyze_think_tag_usage(args.input)
    else:
        # Analyze first
        analyze_think_tag_usage(args.input)
        print()
        
        # Then process
        reprocess_predictions_csv(args.input, args.output)
        
        LOGGER.info("✅ Processing completed successfully!")
        if args.output and args.output != args.input:
            LOGGER.info(f"📁 Original file: {args.input}")
            LOGGER.info(f"📁 Updated file: {args.output}")
        else:
            LOGGER.info(f"📁 Updated file: {args.input}")

if __name__ == "__main__":
    main()