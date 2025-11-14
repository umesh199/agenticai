#!/usr/bin/env python3
"""
wafer_master_analysis_ai.py
Integrated wafer analysis with AI summary generation:
- Detects Yield vs WAT files
- Generates CSVs, histograms, bar charts, correlation heatmaps
- Calls Ollama Mistral API for management-ready summary
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests

# ---------------------------
# CONFIGURATION
# ---------------------------
INPUT_DIR = "./wafer_json_files"  # Directory containing JSON files
OUTPUT_DIR = "./analysis_results"
OLLAMA_API = "http://ibollama.rambus.com:11434/api/generate"
os.makedirs(OUTPUT_DIR, exist_ok=True)

yield_data = []
wat_data = []

# ---------------------------
# STEP 1: PROCESS FILES
# ---------------------------
for file_name in os.listdir(INPUT_DIR):
    if file_name.endswith(".json"):
        file_path = os.path.join(INPUT_DIR, file_name)
        print(f"\nProcessing {file_name}...")
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Detect file type
            sample_value = next(iter(data.values()))
            if "wafers" in sample_value:  # Yield file
                print("Detected Yield file structure.")
                records = []
                for lot_id, lot_info in data.items():
                    wafers = lot_info.get("wafers", {})
                    for wafer_id, wafer_info in wafers.items():
                        facility = wafer_info.get("facility", "UNKNOWN")
                        program = wafer_info.get("programName", "UNKNOWN")
                        total_count = wafer_info.get("totalCount", 0)
                        defects = wafer_info.get("softPartCounts", {})
                        
                        record = {
                            "file": file_name,
                            "lot_id": lot_id,
                            "wafer_id": wafer_id,
                            "facility": facility,
                            "program": program,
                            "totalCount": total_count
                        }
                        record.update(defects)
                        records.append(record)
                
                if records:
                    df = pd.DataFrame(records).fillna(0)
                    fail_cols = [c for c in df.columns if '>' in c]
                    
                    if fail_cols:
                        df['defect_density'] = df[fail_cols].sum(axis=1) / df['totalCount']
                        
                        # Histogram for defect density
                        plt.figure(figsize=(10, 6))
                        sns.histplot(df['defect_density'], bins=50, kde=True)
                        plt.title(f"Defect Density Histogram - {file_name}")
                        plt.xlabel("Defect Density")
                        plt.ylabel("Frequency")
                        plt.savefig(os.path.join(OUTPUT_DIR, f"{file_name}_histogram.png"))
                        plt.close()
                        
                        # Bar chart for top defect categories
                        category_totals = df[fail_cols].sum().sort_values(ascending=False).head(10)
                        plt.figure(figsize=(10, 6))
                        sns.barplot(x=category_totals.index, y=category_totals.values)
                        plt.title(f"Top 10 Defect Categories - {file_name}")
                        plt.xlabel("Defect Category")
                        plt.ylabel("Total Count")
                        plt.xticks(rotation=45)
                        plt.tight_layout()
                        plt.savefig(os.path.join(OUTPUT_DIR, f"{file_name}_top_defects.png"))
                        plt.close()
                        
                        # Correlation heatmap for defect patterns
                        corr = df[fail_cols].corr()
                        plt.figure(figsize=(12, 10))
                        sns.heatmap(corr, cmap='coolwarm')
                        plt.title(f"Correlation Heatmap of Defect Patterns - {file_name}")
                        plt.savefig(os.path.join(OUTPUT_DIR, f"{file_name}_correlation_heatmap.png"))
                        plt.close()
                        
                        yield_data.append(df)
                    else:
                        print(f"No defect columns found in {file_name}.")
                else:
                    print(f"No wafer records found in {file_name}.")
            
            else:  # WAT file
                print("Detected WAT file structure.")
                records = []
                for lot_id, lot_info in data.items():
                    for wafer_key, tests in lot_info.items():
                        if wafer_key == "product":
                            continue
                        for test_name, test_data in tests.items():
                            record = {
                                "file": file_name,
                                "lot_id": lot_id,
                                "wafer": wafer_key,
                                "test_name": test_name,
                                "count": test_data.get("count", 0),
                                "testYield": test_data.get("testYield", 0),
                                "avg": test_data.get("avg", 0),
                                "LowLimit": test_data.get("LowLimit", 0),
                                "highLimit": test_data.get("highLimit", 0)
                            }
                            records.append(record)
                
                if records:
                    df = pd.DataFrame(records)
                    
                    # Histogram for avg values
                    plt.figure(figsize=(10, 6))
                    sns.histplot(df['avg'], bins=50, kde=True)
                    plt.title(f"WAT Test Average Histogram - {file_name}")
                    plt.xlabel("Average Value")
                    plt.ylabel("Frequency")
                    plt.savefig(os.path.join(OUTPUT_DIR, f"{file_name}_wat_avg_histogram.png"))
                    plt.close()
                    
                    # Bar chart for top WAT parameters
                    top_tests = df.groupby("test_name")["avg"].mean().sort_values(ascending=False).head(10)
                    plt.figure(figsize=(10, 6))
                    sns.barplot(x=top_tests.index, y=top_tests.values)
                    plt.title(f"Top 10 WAT Parameters by Avg Value - {file_name}")
                    plt.xlabel("Test Parameter")
                    plt.ylabel("Average Value")
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig(os.path.join(OUTPUT_DIR, f"{file_name}_top_wat_params.png"))
                    plt.close()
                    
                    # Correlation heatmap for WAT parameters
                    pivot_df = df.pivot_table(index="wafer", columns="test_name", values="avg", aggfunc='mean').fillna(0)
                    corr = pivot_df.corr()
                    plt.figure(figsize=(12, 10))
                    sns.heatmap(corr, cmap='coolwarm')
                    plt.title(f"Correlation Heatmap of WAT Parameters - {file_name}")
                    plt.savefig(os.path.join(OUTPUT_DIR, f"{file_name}_wat_correlation_heatmap.png"))
                    plt.close()
                    
                    wat_data.append(df)
                else:
                    print(f"No WAT records found in {file_name}.")
        
        except Exception as e:
            print(f"Error processing {file_name}: {e}")

# ---------------------------
# STEP 2: COMBINE AND BUILD PROMPT
# ---------------------------
summary_prompt = ""

if yield_data:
    combined_yield = pd.concat(yield_data, ignore_index=True)
    combined_yield.to_csv(os.path.join(OUTPUT_DIR, "combined_yield_analysis.csv"), index=False)
    fail_cols_combined = [c for c in combined_yield.columns if '>' in c]
    category_totals = combined_yield[fail_cols_combined].sum().sort_values(ascending=False)
    
    summary_prompt += f"""
Yield Analysis:
Top Defect Categories: {category_totals.head(10).to_dict()}
Average Defect Density: {combined_yield['defect_density'].mean():.4f}
Max Defect Density: {combined_yield['defect_density'].max():.4f}
Total Wafers: {len(combined_yield)}
Total Products: {combined_yield['program'].nunique()}
Total Facilities: {combined_yield['facility'].nunique()}
"""

if wat_data:
    combined_wat = pd.concat(wat_data, ignore_index=True)
    combined_wat.to_csv(os.path.join(OUTPUT_DIR, "combined_wat_analysis.csv"), index=False)
    top_tests_combined = combined_wat.groupby("test_name")["avg"].mean().sort_values(ascending=False).head(10)
    
    summary_prompt += f"""
WAT Analysis:
Top Test Parameters by Avg Value: {top_tests_combined.to_dict()}
Total WAT Records: {len(combined_wat)}
"""

# ---------------------------
# STEP 3: CALL OLLAMA FOR SUMMARY
# ---------------------------
if summary_prompt.strip():
    prompt = f"""
Can you observe and share some insights on Wafer analysis:
- Bad defects on various products
- Type of defects and sort based on largest category
- Analyze defect density and its impact
- Create some histogram insights

Data Summary:
{summary_prompt}

Please provide a structured summary for senior management with:
- Executive Summary
- Key Observations
- Defect Density Insights
- Top Defect Categories
- WAT Parameter Trends
- Recommendations
"""
    try:
        response = requests.post(OLLAMA_API, json={"model": "mistral", "prompt": prompt}, stream=True)
        summary_text = ""
        for line in response.iter_lines():
            if line:
                try:
                    chunk = json.loads(line)
                    summary_text += chunk.get("response", "")
                except json.JSONDecodeError:
                    continue
        
        # Save summary to file
        summary_file = os.path.join(OUTPUT_DIR, "management_summary.txt")
        with open(summary_file, "w") as f:
            f.write(summary_text)
        
        print("\n✅ AI-Generated Summary saved to management_summary.txt")
        print("\nSummary Preview:\n", summary_text[:1000], "...")
    except Exception as e:
        print(f"Error calling Ollama API: {e}")
else:
    print("No data available to generate summary.")
