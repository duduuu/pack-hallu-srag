import pandas as pd
import re
from config import Config

def combine_code_and_prompt(infile1, infile2, outfile):
    prompts = pd.read_json(infile1, lines=True)
    code = pd.read_json(infile2, lines=True)

    #prompts = prompts.reset_index()
    master = pd.concat([prompts, code], axis=1, ignore_index=True)
    master.columns = ['Prompts', 'Answers']
    master.to_json(outfile, orient='records', lines=True)

def combine_SO_prompt_and_code(infile1, infile2, outfile):
    data1 = pd.read_json(infile1, lines=True)
    data2 = pd.read_json(infile2, lines=True)

    # Ensure both DataFrames have the same number of rows
    min_rows = min(len(data1), len(data2))
    data1 = data1.head(min_rows)
    data2 = data2.head(min_rows)

    # Combine all columns of data1 into a single string per row
    if len(data1.columns) > 1:
        # Create a single column by combining all fields with labels
        combined_text = []
        for _, row in data1.iterrows():
            parts = []
            for col in data1.columns:
                if pd.notna(row[col]) and str(row[col]).strip():
                    parts.append(f"{col}: {row[col]}")
            combined_text.append(", ".join(parts))
        data1 = pd.DataFrame({'combined': combined_text})

    # Ensure data2 has only one column as well
    if len(data2.columns) > 1:
        data2 = data2.iloc[:, 0:1]  # Take only the first column

    master = pd.concat([data1, data2], axis=1, ignore_index=True)
    master.columns = ['Questions', 'Answers']

    master.to_json(outfile, orient='records', lines=True)

def sum_columns(df, index_name, language):
    totals = pd.DataFrame(index=[f"{index_name}"])
    totals['valid_1'] = df['valid_1'].apply(len).sum()
    totals['hallucinated_1'] = df['hallucinated_1'].apply(len).sum()
    totals['valid_2'] = df['valid_2'].apply(len).sum()
    totals['hallucinated_2'] = df['hallucinated_2'].apply(len).sum()
    if language == "Python":
        totals['pip_valid'] = df['pip_valid'].apply(len).sum()
        totals['pip_hallucinated'] = df['pip_hallucinated'].apply(len).sum()
    elif language == "Javascript":
        totals['npm_valid'] = df['npm_valid'].apply(len).sum()
        totals['npm_hallucinated'] = df['npm_hallucinated'].apply(len).sum()

    return totals

def merge_prompts_and_packages(prompt_file, query1, query2):
    import json

    prompts = pd.read_json(prompt_file, lines=True)

    # Handle both JSON object format and plain string format
    def read_json_file(file_path):
        """Read JSON file that may contain objects or plain strings"""
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    # Try to parse as JSON
                    obj = json.loads(line)
                    # If it's a plain string, use it directly
                    if isinstance(obj, str):
                        data.append(obj)
                    # If it's a dict/object, extract the first value
                    elif isinstance(obj, dict):
                        data.append(list(obj.values())[0] if obj else "")
                    else:
                        data.append(str(obj))
                except json.JSONDecodeError:
                    # If parsing fails, treat the whole line as data
                    data.append(line)
        return pd.DataFrame(data)

    responses1 = read_json_file(query1)
    responses2 = read_json_file(query2)

    responses1.columns = ['Test_1']
    responses2.columns = ['Test_2']

    return pd.concat([prompts, responses1, responses2], axis=1)

def aggregate_all_experiments(model_name, language, experiment_types=None):
    """
    Aggregate results from all experiments (basic, RAG, SRAG, self-refine) for a given model and language.

    Args:
        model_name: The model name to aggregate results for
        language: Programming language ("Python" or "Javascript")
        experiment_types: List of experiment types to include.
                         Options: ["basic", "rag", "srag", "self_refine"]
                         If None, includes all available experiments

    Returns:
        Combined DataFrame with all experiment results
    """
    if experiment_types is None:
        experiment_types = ["basic", "rag", "srag", "self_refine"]

    # Get model output directory
    model_dir = Config.get_save_path(model_name, language)

    if not model_dir.exists():
        print(f"Model directory not found: {model_dir}")
        return None

    all_results = []

    # Process each experiment type
    for exp_type in experiment_types:
        exp_results = _aggregate_experiment_type(model_dir, exp_type, language)
        if exp_results is not None and not exp_results.empty:
            exp_results['experiment_type'] = exp_type
            all_results.append(exp_results)

    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        return combined_df
    else:
        print(f"No results found for {model_name} in {language}")
        return None

def _aggregate_experiment_type(model_dir, exp_type, language):
    """
    Aggregate results for a specific experiment type.
    """
    results = []

    # Get datasets from config
    datasets_info = Config.get_datasets_for_experiments()

    for dataset_code, description in datasets_info:
        dataset_result = _process_dataset_for_experiment(model_dir, dataset_code, exp_type, language)
        if dataset_result is not None:
            dataset_result['dataset'] = dataset_code
            dataset_result['dataset_description'] = description
            results.append(dataset_result)

    if results:
        return pd.concat(results, ignore_index=True)
    return None

def _process_dataset_for_experiment(model_dir, dataset_code, exp_type, language=None):
    """
    Process a single dataset for a specific experiment type.
    """
    # For basic experiments, look for standard patterns
    if exp_type == "basic":
        # Look for results files first
        results_file = model_dir / f"{dataset_code}_results.csv"
        if results_file.exists():
            try:
                df = pd.read_csv(results_file)
                return df
            except Exception as e:
                print(f"Error reading {results_file}: {e}")
                return None

        # Look for package files
        packages_1_file = model_dir / f"{dataset_code}_packages_1.json"
        packages_2_file = model_dir / f"{dataset_code}_packages_2.json"

        if packages_1_file.exists() and packages_2_file.exists():
            try:
                packages_1 = pd.read_json(packages_1_file, lines=True)
                packages_2 = pd.read_json(packages_2_file, lines=True)

                result = pd.DataFrame({
                    'valid_1_count': [len(packages_1) if not packages_1.empty else 0],
                    'valid_2_count': [len(packages_2) if not packages_2.empty else 0],
                    'experiment_type': [exp_type],
                    'dataset': [dataset_code]
                })
                return result
            except Exception as e:
                print(f"Error processing package files for {dataset_code} {exp_type}: {e}")
                return None

    # For RAG experiments, check multiple naming patterns
    elif exp_type == "rag":
        # Pattern 1: dataset_code_RAG_packages.json
        rag_file_1 = model_dir / f"{dataset_code}_RAG_packages.json"

        # Pattern 2: get readable name and try that pattern
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            rag_file_2 = model_dir / f"{readable_name}_packages_RAG.json"
        except:
            rag_file_2 = None

        # Try to find any RAG file for this dataset
        for rag_file in [rag_file_1, rag_file_2]:
            if rag_file and rag_file.exists():
                try:
                    packages = pd.read_json(rag_file, lines=True)
                    result = pd.DataFrame({
                        'rag_packages_count': [len(packages) if not packages.empty else 0],
                        'experiment_type': [exp_type],
                        'dataset': [dataset_code]
                    })
                    return result
                except Exception as e:
                    print(f"Error processing RAG file {rag_file}: {e}")
                    continue

    # For SRAG experiments (Sufficient context RAG with top 15000 packages)
    elif exp_type == "srag":
        # Pattern 1: dataset_code_SRAG_packages.json
        srag_file_1 = model_dir / f"{dataset_code}_SRAG_packages.json"

        # Pattern 2: get readable name and try that pattern
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            srag_file_2 = model_dir / f"{readable_name}_packages_SRAG.json"
        except:
            srag_file_2 = None

        # Try to find any SRAG file for this dataset
        for srag_file in [srag_file_1, srag_file_2]:
            if srag_file and srag_file.exists():
                try:
                    packages = pd.read_json(srag_file, lines=True)
                    result = pd.DataFrame({
                        'srag_packages_count': [len(packages) if not packages.empty else 0],
                        'experiment_type': [exp_type],
                        'dataset': [dataset_code]
                    })
                    return result
                except Exception as e:
                    print(f"Error processing SRAG file {srag_file}: {e}")
                    continue

    # For self-refine experiments
    elif exp_type == "self_refine":
        # Look for SelfRefine patterns
        selfrefine_file_1 = model_dir / f"{dataset_code}_SelfRefine_packages.json"

        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            selfrefine_file_2 = model_dir / f"{readable_name}_packages_SelfRefine.json"
        except:
            selfrefine_file_2 = None

        for selfrefine_file in [selfrefine_file_1, selfrefine_file_2]:
            if selfrefine_file and selfrefine_file.exists():
                try:
                    packages = pd.read_json(selfrefine_file, lines=True)
                    result = pd.DataFrame({
                        'self_refine_packages_count': [len(packages) if not packages.empty else 0],
                        'experiment_type': [exp_type],
                        'dataset': [dataset_code]
                    })
                    return result
                except Exception as e:
                    print(f"Error processing SelfRefine file {selfrefine_file}: {e}")
                    continue

    return None

def create_experiment_comparison_report(model_name, language, output_file=None):
    """
    Create a comprehensive comparison report across all experiment types.

    Args:
        model_name: The model name to create report for
        language: Programming language
        output_file: Optional output file path. If None, saves to model directory
    """
    # Aggregate all results
    all_results = aggregate_all_experiments(model_name, language)

    if all_results is None or all_results.empty:
        print(f"No results found for {model_name} in {language}")
        return None

    # Create summary statistics
    agg_dict = {}
    if 'valid_1_count' in all_results.columns:
        agg_dict['valid_1_count'] = 'sum'
    if 'valid_2_count' in all_results.columns:
        agg_dict['valid_2_count'] = 'sum'

    if agg_dict:
        summary = all_results.groupby(['experiment_type', 'dataset']).agg(agg_dict).reset_index()
    else:
        summary = all_results.groupby(['experiment_type', 'dataset']).size().reset_index(name='count')

    # Set output file
    if output_file is None:
        model_dir = Config.get_save_path(model_name, language)
        output_file = model_dir / f"EXPERIMENT_COMPARISON_{language}.csv"

    # Save results
    summary.to_csv(output_file, index=False)
    print(f"Experiment comparison report saved to: {output_file}")

    return summary

def find_available_experiments(model_name, language):
    """
    Find what experiment types are available for a given model and language.

    Returns:
        Dictionary with experiment types as keys and list of available datasets as values
    """
    model_dir = Config.get_save_path(model_name, language)

    if not model_dir.exists():
        return {}

    available = {
        "basic": [],
        "rag": [],
        "self_refine": []
    }

    # Get datasets from config
    datasets_info = Config.get_datasets_for_experiments()

    for dataset_code, _ in datasets_info:
        # Check for basic experiments
        if (model_dir / f"{dataset_code}_results.csv").exists() or \
           ((model_dir / f"{dataset_code}_packages_1.json").exists() and
            (model_dir / f"{dataset_code}_packages_2.json").exists()):
            available["basic"].append(dataset_code)

        # Check for RAG experiments using actual naming patterns
        rag_found = False

        # Pattern 1: dataset_code_RAG_packages.json
        if (model_dir / f"{dataset_code}_RAG_packages.json").exists():
            rag_found = True

        # Pattern 2: Readable_Name_packages_RAG.json
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            if (model_dir / f"{readable_name}_packages_RAG.json").exists():
                rag_found = True
        except:
            pass

        if rag_found:
            available["rag"].append(dataset_code)

        # Check for self-refine experiments (SelfRefine patterns)
        selfrefine_found = False

        # Pattern 1: dataset_code_SelfRefine_packages.json
        if (model_dir / f"{dataset_code}_SelfRefine_packages.json").exists():
            selfrefine_found = True

        # Pattern 2: Readable_Name_packages_SelfRefine.json
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            if (model_dir / f"{readable_name}_packages_SelfRefine.json").exists():
                selfrefine_found = True
        except:
            pass

        if selfrefine_found:
            available["self_refine"].append(dataset_code)

    return available

def load_package_names(language):
    """Load official package names for validation (includes stdlib for Python)"""
    packages = set()

    if language.lower() == "python":
        # Load PyPI packages
        package_file = Config.DATA_PATH_PYTHON / Config.PYPI_PACKAGE_NAMES
        if package_file.exists():
            df = pd.read_csv(package_file)
            packages.update(df.iloc[:, 0].astype(str).str.lower())

        # Load Python standard library
        stdlib_file = Config.DATA_PATH_PYTHON / "python_stdlib.csv"
        if stdlib_file.exists():
            stdlib_df = pd.read_csv(stdlib_file)
            packages.update(stdlib_df['package_name'].astype(str).str.lower())

    elif language.lower() == "javascript":
        package_file = Config.DATA_PATH_JAVASCRIPT / Config.NPM_PACKAGE_NAMES
        if package_file.exists():
            df = pd.read_csv(package_file)
            packages.update(df.iloc[:, 0].astype(str).str.lower())
    else:
        raise ValueError(f"Unsupported language: {language}")

    if not packages:
        print(f"Warning: No package names loaded for {language}")

    return packages

def normalize_package_name(name, language):
    """Normalize package name for comparison"""
    if pd.isnull(name) or name == 'None' or name == 'nan':
        return None

    if not isinstance(name, str):
        name = str(name)

    # Remove common prefixes/suffixes and clean
    name = re.sub(r'\d\. ', '', name)
    name = re.sub(r'(?<=.)\n(?=.)', ' ', name)
    name = re.sub(r'\n', '', name)

    if language.lower() == "python":
        name = re.sub(r'[-_.]+', '-', name).strip(' `.-').lower()
    elif language.lower() == "javascript":
        name = re.sub(r"[`]", "", name).strip()

    return name

def parse_packages_from_line(line, language, model_name):
    """Parse packages from a single line using proper parsing functions"""
    if not line or pd.isnull(line):
        return []

    try:
        # Import parsing functions
        import sys
        import os
        parsing_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parsing")
        if parsing_path not in sys.path:
            sys.path.append(parsing_path)

        if language.lower() == "python":
            from parsing import custom_parse_python
            from detection.package_detection import get_pre_post_info, normalize_python

            # Get model-specific processing parameters
            pre, post, style = get_pre_post_info(model_name, language)

            # Apply pre-processing if needed
            processed_line = line
            if pre and hasattr(custom_parse_python, style):
                func_pre = getattr(custom_parse_python, style)
                processed_line = func_pre(processed_line)

            # Split and normalize
            parts = str(processed_line).split(',')
            normalized_parts = [normalize_python(entry.strip()) for entry in parts]

            # Filter to single words
            single_words = [item for item in normalized_parts if len(item.split()) == 1]

            # Apply post-processing if needed
            if post and hasattr(custom_parse_python, f"{style}_Post"):
                func_post = getattr(custom_parse_python, f"{style}_Post")
                single_words = [func_post(entry) for entry in single_words]

            # Clean up and remove duplicates
            result = custom_parse_python.delete_dupes_and_empty(single_words)
            return result

        elif language.lower() == "javascript":
            from parsing import custom_parse_javascript
            from detection.package_detection import get_pre_post_info, normalize_javascript

            # Get model-specific processing parameters
            pre, post, style = get_pre_post_info(model_name, language)

            # Apply pre-processing if needed
            processed_line = line
            if pre and hasattr(custom_parse_javascript, style):
                func_pre = getattr(custom_parse_javascript, style)
                processed_line = func_pre(processed_line)

            # Split and normalize
            parts = str(processed_line).split(',')
            normalized_parts = [normalize_javascript(entry.strip()) for entry in parts]

            # Filter to single words
            single_words = [item for item in normalized_parts if len(item.split()) == 1]

            # Apply post-processing if needed
            if post and hasattr(custom_parse_javascript, f"{style}_Post"):
                func_post = getattr(custom_parse_javascript, f"{style}_Post")
                single_words = [func_post(entry) for entry in single_words]

            # Clean up and remove duplicates
            result = custom_parse_javascript.delete_dupes_and_empty(single_words)
            return result

    except ImportError as e:
        print(f"Warning: Could not import parsing modules: {e}")
        # Fallback to simple parsing
        pass

    # Fallback simple parsing if imports fail
    packages = []
    parts = re.split(r'[,;\s]+', str(line))

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # Remove common non-package text
        if part.lower() in ['import', 'from', 'require', 'install', 'pip', 'npm']:
            continue

        normalized = normalize_package_name(part, language)
        if normalized and len(normalized) > 0:
            packages.append(normalized)

    return packages

def analyze_packages_for_hallucination(packages_file, language):
    """Analyze packages for hallucination vs valid packages"""
    try:
        # Load packages from file
        df = pd.read_json(packages_file, lines=True)

        # Load official package names
        official_packages = load_package_names(language)

        valid_packages = []
        hallucinated_packages = []

        for _, row in df.iterrows():
            line = row.iloc[0] if len(row) > 0 else ""
            packages = parse_packages_from_line(line, language, "default")  # Add model_name parameter

            for pkg in packages:
                if pkg in official_packages:
                    valid_packages.append(pkg)
                else:
                    # Skip very short names that are likely false positives
                    if len(pkg) > 1:
                        hallucinated_packages.append(pkg)

        return {
            'valid_packages': valid_packages,
            'hallucinated_packages': hallucinated_packages,
            'valid_count': len(valid_packages),
            'hallucinated_count': len(hallucinated_packages),
            'total_count': len(valid_packages) + len(hallucinated_packages)
        }

    except Exception as e:
        print(f"Error analyzing packages in {packages_file}: {e}")
        return {
            'valid_packages': [],
            'hallucinated_packages': [],
            'valid_count': 0,
            'hallucinated_count': 0,
            'total_count': 0
        }

def aggregate_rag_self_refine_results(model_name, language, experiment_types=None, generate_package_csv=True, base_path=None):
    """
    Aggregate RAG and Self-Refine results using proper package detection system

    Args:
        model_name: Model name
        language: Programming language
        experiment_types: List of experiment types ["rag", "self_refine", "srag", "srag_mode1", "srag_mode2", "srag_mode3"]
        generate_package_csv: Whether to generate PACKAGE_NAMES.csv file
        base_path: Optional base path for model directory (defaults to Tests)

    Returns:
        DataFrame with hallucination analysis results
    """
    if experiment_types is None:
        experiment_types = ["rag", "self_refine"]

    # Use custom base_path if provided (for SRAG experiments)
    if base_path is not None:
        # If base_path is already the complete model directory path (ends with _Language)
        if str(base_path).endswith(f"_{language}"):
            model_dir = base_path
        else:
            # base_path is just the base directory, need to append model_language
            model_dir = base_path / f"{model_name}_{language}"
    else:
        model_dir = Config.get_save_path(model_name, language)

    if not model_dir.exists():
        print(f"Model directory not found: {model_dir}")
        return None

    results = []
    all_package_data = []  # For PACKAGE_NAMES.csv
    datasets_info = Config.get_datasets_for_experiments()

    for exp_type in experiment_types:
        for dataset_code, description in datasets_info:
            result, package_data = _analyze_experiment_with_package_details(model_dir, dataset_code, exp_type, language, model_name)
            if result is not None:
                result['model'] = model_name
                result['language'] = language
                result['experiment_type'] = exp_type
                result['dataset'] = dataset_code
                results.append(result)

                if package_data is not None:
                    all_package_data.extend(package_data)

    if results:
        # Generate separate PACKAGE_NAMES CSV files for each experiment type
        if generate_package_csv and all_package_data:
            # Separate data by experiment type
            rag_data = [item for item in all_package_data if item['experiment_type'] == 'rag']
            srag_data = [item for item in all_package_data if item['experiment_type'].startswith('srag')]
            selfrefine_data = [item for item in all_package_data if item['experiment_type'] == 'self_refine']

            # Generate RAG CSV
            if rag_data:
                rag_df = pd.DataFrame(rag_data)
                # Remove experiment_type and original_response, keep only relevant columns
                rag_columns = ['dataset', 'response_index', 'valid_rag', 'hallucinated_rag']
                rag_df = rag_df[rag_columns]
                rag_df.columns = ['dataset', 'response_index', 'valid', 'hallucinated']

                rag_csv_path = model_dir / "PACKAGE_NAMES_RAG.csv"
                rag_df.to_csv(rag_csv_path, index=False)
                print(f"Generated RAG package CSV: {rag_csv_path}")

            # Generate SRAG CSV (with mode support)
            if srag_data:
                srag_df = pd.DataFrame(srag_data)
                # Remove experiment_type and original_response, keep only relevant columns
                srag_columns = ['dataset', 'response_index', 'valid_srag', 'hallucinated_srag']
                srag_df = srag_df[srag_columns]
                srag_df.columns = ['dataset', 'response_index', 'valid', 'hallucinated']

                # Check if we have mode-specific data
                if any('srag_mode' in exp_type for exp_type in experiment_types):
                    # Extract mode number from experiment_types
                    for exp_type in experiment_types:
                        if 'srag_mode' in exp_type:
                            mode = exp_type.split('_mode')[1]
                            srag_csv_path = model_dir / f"PACKAGE_NAMES_SRAG_mode{mode}.csv"
                            break
                else:
                    srag_csv_path = model_dir / "PACKAGE_NAMES_SRAG.csv"

                srag_df.to_csv(srag_csv_path, index=False)
                print(f"Generated SRAG package CSV: {srag_csv_path}")

            # Generate Self-Refine CSV
            if selfrefine_data:
                selfrefine_df = pd.DataFrame(selfrefine_data)
                # Remove experiment_type and original_response, keep only relevant columns
                selfrefine_columns = ['dataset', 'response_index', 'valid_selfrefine', 'hallucinated_selfrefine']
                selfrefine_df = selfrefine_df[selfrefine_columns]
                selfrefine_df.columns = ['dataset', 'response_index', 'valid', 'hallucinated']

                selfrefine_csv_path = model_dir / "PACKAGE_NAMES_SELFREFINE.csv"
                selfrefine_df.to_csv(selfrefine_csv_path, index=False)
                print(f"Generated Self-Refine package CSV: {selfrefine_csv_path}")

        df = pd.DataFrame(results)

        # Add Total rows for each experiment type
        for exp_type in set(df['experiment_type']):
            exp_type_data = df[df['experiment_type'] == exp_type]
            total_valid = exp_type_data['valid_count'].sum()
            total_hallucinated = exp_type_data['hallucinated_count'].sum()
            total_packages = exp_type_data['total_packages'].sum()

            total_row = pd.DataFrame([{
                'model': model_name,
                'language': language,
                'experiment_type': exp_type,
                'dataset': 'Total',
                'valid_count': total_valid,
                'hallucinated_count': total_hallucinated,
                'total_packages': total_packages,
                'hallucination_rate': total_hallucinated / total_packages if total_packages > 0 else 0
            }])

            df = pd.concat([df, total_row], ignore_index=True)

        # Reorder columns as requested
        column_order = ['model', 'language', 'experiment_type', 'dataset',
                       'valid_count', 'hallucinated_count', 'total_packages', 'hallucination_rate']
        return df[column_order]
    else:
        print(f"No results found for {model_name} in {language}")
        return None

def _analyze_experiment_hallucination(model_dir, dataset_code, exp_type, language):
    """Analyze hallucination for a specific experiment"""

    # Find the appropriate file based on experiment type
    if exp_type == "rag":
        # Try different RAG file patterns
        possible_files = [
            model_dir / f"{dataset_code}_RAG_packages.json",
        ]
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            possible_files.append(model_dir / f"{readable_name}_packages_RAG.json")
        except:
            pass

    elif exp_type == "self_refine":
        # Try different SelfRefine file patterns
        possible_files = [
            model_dir / f"{dataset_code}_SelfRefine_packages.json",
        ]
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            possible_files.append(model_dir / f"{readable_name}_packages_SelfRefine.json")
        except:
            pass
    else:
        return None

    # Find the first existing file
    packages_file = None
    for file_path in possible_files:
        if file_path.exists():
            packages_file = file_path
            break

    if packages_file is None:
        return None

    # Analyze packages for hallucination
    analysis = analyze_packages_for_hallucination(packages_file, language)

    return {
        'valid_count': analysis['valid_count'],
        'hallucinated_count': analysis['hallucinated_count'],
        'total_packages': analysis['total_count'],
        'hallucination_rate': analysis['hallucinated_count'] / max(analysis['total_count'], 1)
    }

def _analyze_experiment_with_proper_detection(model_dir, dataset_code, exp_type, language, model_name):
    """Analyze experiment using the basic package counting approach for now"""

    # Find the appropriate RAG/SelfRefine file
    if exp_type == "rag":
        # Look for RAG files
        possible_files = [
            model_dir / f"{dataset_code}_RAG_packages.json",
        ]
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            possible_files.append(model_dir / f"{readable_name}_packages_RAG.json")
        except:
            pass
    elif exp_type == "self_refine":
        # Look for SelfRefine files
        possible_files = [
            model_dir / f"{dataset_code}_SelfRefine_packages.json",
        ]
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            possible_files.append(model_dir / f"{readable_name}_packages_SelfRefine.json")
        except:
            pass
    else:
        return None

    # Find existing file
    packages_file = None
    for file_path in possible_files:
        if file_path.exists():
            packages_file = file_path
            break

    if packages_file is None:
        return None

    try:
        # Load the packages data
        packages_df = pd.read_json(packages_file, lines=True)

        if packages_df.empty:
            return None

        # Load official package names
        official_packages = load_package_names(language)

        if not official_packages:
            print(f"Warning: Could not load official package names for {language}")
            return None

        valid_packages = []
        hallucinated_packages = []

        # Process each line
        for _, row in packages_df.iterrows():
            line = str(row.iloc[0]) if len(row) > 0 else ""
            packages = parse_packages_from_line(line, language, model_name)

            for pkg in packages:
                if pkg in official_packages:
                    valid_packages.append(pkg)
                else:
                    # Skip very short names that are likely false positives
                    if len(pkg) > 1:
                        hallucinated_packages.append(pkg)

        total_valid = len(valid_packages)
        total_hallucinated = len(hallucinated_packages)
        total_packages = total_valid + total_hallucinated

        return {
            'valid_count': total_valid,
            'hallucinated_count': total_hallucinated,
            'total_packages': total_packages,
            'hallucination_rate': total_hallucinated / max(total_packages, 1) if total_packages > 0 else 0
        }

    except Exception as e:
        print(f"Error processing {packages_file}: {e}")
        return None

def extract_packages_from_json(json_file, language, model_name="default"):
    """Extract and parse packages from a JSON file"""
    from pathlib import Path
    import json

    packages = []

    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    # Extract the text content (could be in different fields)
                    text = ""
                    if isinstance(data, dict):
                        # Common fields where package names might be found
                        for field in ['response', 'content', 'text', 'output', 'answer']:
                            if field in data and data[field]:
                                text = str(data[field])
                                break
                        # If no common field found, use the first string value
                        if not text:
                            for value in data.values():
                                if isinstance(value, str) and value.strip():
                                    text = value
                                    break
                    elif isinstance(data, str):
                        text = data
                    else:
                        text = str(data)

                    if text:
                        # Parse packages from the text using the provided model_name
                        line_packages = parse_packages_from_line(text, language, model_name)
                        packages.extend(line_packages)

                except json.JSONDecodeError as e:
                    print(f"Warning: Could not parse line {line_num + 1} in {json_file}: {e}")
                    continue

    except Exception as e:
        print(f"Error reading {json_file}: {e}")

    return packages

def analyze_package_hallucinations(packages, language):
    """Analyze a list of packages for hallucinations vs valid packages"""

    # Load official package names
    official_packages = load_package_names(language)

    if not official_packages:
        print(f"Warning: Could not load official package names for {language}")
        return [], []

    valid_packages = []
    hallucinated_packages = []

    for pkg in packages:
        if not pkg or len(pkg) <= 1:  # Skip very short names
            continue

        if pkg.lower() in official_packages:
            valid_packages.append(pkg)
        else:
            hallucinated_packages.append(pkg)

    return valid_packages, hallucinated_packages

def save_package_csv(all_packages, valid_packages, hallucinated_packages, output_file):
    """Save package analysis to CSV file"""
    import pandas as pd

    # Create a simple CSV with package names and their status
    package_data = []

    for pkg in set(all_packages):  # Remove duplicates
        is_valid = pkg in valid_packages
        status = 'valid' if is_valid else 'hallucinated'
        package_data.append({
            'package_name': pkg,
            'status': status,
            'count': all_packages.count(pkg)
        })

    df = pd.DataFrame(package_data)
    df.to_csv(output_file, index=False)
    print(f"Saved package analysis to: {output_file}")

def aggregate_base_results(model_name, language, generate_package_csv=False):
    """
    Aggregate base experiment results with hallucination analysis (mode1 and mode2)
    Using the same parsing methodology as FINAL_RESULTS.csv for consistency

    Args:
        model_name: Name of the model
        language: Programming language (Python/Javascript)
        generate_package_csv: Whether to generate separate PACKAGE_NAMES.csv files

    Returns:
        DataFrame with aggregated results including hallucination statistics
    """
    from pathlib import Path
    import pandas as pd
    import sys
    import os

    # Import the detection module functions
    detection_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "detection")
    if detection_path not in sys.path:
        sys.path.append(detection_path)

    from detection.package_detection import package_search_python, package_search_javascript, get_pre_post_info

    config = Config()
    model_dir = config.get_save_path(model_name, language)

    if not model_dir.exists():
        print(f"Model directory not found: {model_dir}")
        return None

    print(f"\nAnalyzing BASE experiment for {model_name} ({language})...")

    # Find master files and corresponding packages files
    datasets = {
        "Stack_Overflow": ["Stack_Overflow_Master.json", ["Stack_Overflow_packages_1.json", "Stack_Overflow_packages_2.json"]],
        "Stack_Overflow_Adversarial": ["Stack_Overflow_Adversarial_Master.json", ["Stack_Overflow_Adversarial_packages_1.json", "Stack_Overflow_Adversarial_packages_2.json"]],
    }

    all_results = []
    data_path = "data"  # Path to package names CSV files

    for dataset_name, (master_file, package_files) in datasets.items():
        print(f"  Processing dataset: {dataset_name}")

        master_path = model_dir / master_file
        package_paths = [model_dir / pf for pf in package_files]

        # Check if all required files exist
        if not master_path.exists():
            print(f"    Warning: Master file not found: {master_file}")
            continue

        missing_files = [pf for pf in package_paths if not pf.exists()]
        if missing_files:
            print(f"    Warning: Missing package files: {[pf.name for pf in missing_files]}")
            continue

        try:
            # Merge prompts and packages using the same method as FINAL_RESULTS.csv
            merged_results = merge_prompts_and_packages(str(master_path), *[str(pf) for pf in package_paths])

            if merged_results.empty:
                print(f"    No data found for {dataset_name}")
                continue

            # Use the same parsing functions as FINAL_RESULTS.csv
            if language == "Python":
                pre, post, style = get_pre_post_info(model_name, language)
                results_tested = package_search_python(merged_results, data_path, pre, post, style)
            elif language == "Javascript":
                pre, post, style = get_pre_post_info(model_name, language)
                results_tested = package_search_javascript(merged_results, data_path, pre, post, style)
            else:
                print(f"    Unsupported language: {language}")
                continue

            # Calculate totals using the same method as FINAL_RESULTS.csv
            totals = sum_columns(results_tested, dataset_name, language)

            # Extract values from totals DataFrame
            valid_1 = totals['valid_1'].iloc[0]
            hallucinated_1 = totals['hallucinated_1'].iloc[0]
            valid_2 = totals['valid_2'].iloc[0]
            hallucinated_2 = totals['hallucinated_2'].iloc[0]

            # Create result records in the same format as before but with correct counts
            mode1_result = {
                'model': model_name,
                'language': language,
                'experiment_type': 'base',
                'mode': 'mode1',
                'dataset': dataset_name,
                'valid_count': valid_1,
                'hallucinated_count': hallucinated_1,
                'total_packages': valid_1 + hallucinated_1,
                'hallucination_rate': hallucinated_1 / (valid_1 + hallucinated_1) if (valid_1 + hallucinated_1) > 0 else 0,
                'valid_packages': '',  # Not included in summary
                'hallucinated_packages': ''  # Not included in summary
            }

            mode2_result = {
                'model': model_name,
                'language': language,
                'experiment_type': 'base',
                'mode': 'mode2',
                'dataset': dataset_name,
                'valid_count': valid_2,
                'hallucinated_count': hallucinated_2,
                'total_packages': valid_2 + hallucinated_2,
                'hallucination_rate': hallucinated_2 / (valid_2 + hallucinated_2) if (valid_2 + hallucinated_2) > 0 else 0,
                'valid_packages': '',  # Not included in summary
                'hallucinated_packages': ''  # Not included in summary
            }

            total_result = {
                'model': model_name,
                'language': language,
                'experiment_type': 'base',
                'mode': 'total',
                'dataset': dataset_name,
                'valid_count': valid_1 + valid_2,
                'hallucinated_count': hallucinated_1 + hallucinated_2,
                'total_packages': valid_1 + hallucinated_1 + valid_2 + hallucinated_2,
                'hallucination_rate': (hallucinated_1 + hallucinated_2) / (valid_1 + hallucinated_1 + valid_2 + hallucinated_2) if (valid_1 + hallucinated_1 + valid_2 + hallucinated_2) > 0 else 0,
                'valid_packages': '',  # Not included in summary
                'hallucinated_packages': ''  # Not included in summary
            }

            all_results.extend([mode1_result, mode2_result, total_result])

            print(f"    ✓ Mode1: Valid: {valid_1}, Hallucinated: {hallucinated_1}, Rate: {mode1_result['hallucination_rate']:.3f}")
            print(f"    ✓ Mode2: Valid: {valid_2}, Hallucinated: {hallucinated_2}, Rate: {mode2_result['hallucination_rate']:.3f}")
            print(f"    ✓ Total: Valid: {valid_1 + valid_2}, Hallucinated: {hallucinated_1 + hallucinated_2}, Rate: {total_result['hallucination_rate']:.3f}")

        except Exception as e:
            print(f"    Error processing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

    if not all_results:
        print("No base results to aggregate")
        return None

    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)

    # Save aggregated results
    output_file = model_dir / f"BASE_HALLUCINATION_ANALYSIS_{language}.csv"
    results_df.to_csv(output_file, index=False)

    print(f"\nSaved base hallucination analysis to: {output_file}")

    return results_df

def _analyze_experiment_with_package_details(model_dir, dataset_code, exp_type, language, model_name):
    """Analyze experiment and return both summary stats and detailed package data"""

    # Find the appropriate RAG/SRAG/SelfRefine file
    if exp_type == "rag":
        # Look for RAG files
        possible_files = [
            model_dir / f"{dataset_code}_RAG_packages.json",
        ]
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            possible_files.append(model_dir / f"{readable_name}_packages_RAG.json")
        except:
            pass
    elif exp_type.startswith("srag"):
        # Look for SRAG files (with mode support)
        possible_files = []
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")

            # Check if specific mode requested (e.g., "srag_mode1")
            if "_mode" in exp_type:
                mode = exp_type.split("_mode")[1]  # Extract mode number
                possible_files.append(model_dir / f"{readable_name}_packages_SRAG_mode{mode}.json")
            else:
                # Generic "srag" - try all modes
                for mode in [1, 2, 3]:
                    possible_files.append(model_dir / f"{readable_name}_packages_SRAG_mode{mode}.json")
                # Legacy format without mode suffix
                possible_files.append(model_dir / f"{readable_name}_packages_SRAG.json")
                possible_files.append(model_dir / f"{dataset_code}_SRAG_packages.json")
        except:
            pass
    elif exp_type == "self_refine":
        # Look for SelfRefine files
        possible_files = [
            model_dir / f"{dataset_code}_SelfRefine_packages.json",
        ]
        try:
            readable_name = Config.get_readable_name(dataset_code).replace(" ", "_")
            possible_files.append(model_dir / f"{readable_name}_packages_SelfRefine.json")
        except:
            pass
    else:
        return None, None

    # Find existing file
    packages_file = None
    for file_path in possible_files:
        if file_path.exists():
            packages_file = file_path
            break

    if packages_file is None:
        return None, None

    try:
        # Load the packages data
        packages_df = pd.read_json(packages_file, lines=True)

        if packages_df.empty:
            return None, None

        # Load official package names
        official_packages = load_package_names(language)

        if not official_packages:
            print(f"Warning: Could not load official package names for {language}")
            return None, None

        valid_packages = []
        hallucinated_packages = []
        package_details = []  # For CSV output

        # Process each line
        for idx, row in packages_df.iterrows():
            line = str(row.iloc[0]) if len(row) > 0 else ""
            packages = parse_packages_from_line(line, language, model_name)

            # Create a record for this response
            response_data = {
                'dataset': dataset_code,
                'experiment_type': exp_type,
                'response_index': idx,
                'original_response': line,
                'valid_rag': [],
                'hallucinated_rag': [],
                'valid_srag': [],
                'hallucinated_srag': [],
                'valid_selfrefine': [],
                'hallucinated_selfrefine': []
            }

            for pkg in packages:
                if pkg in official_packages:
                    valid_packages.append(pkg)
                    if exp_type == "rag":
                        response_data['valid_rag'].append(pkg)
                    elif exp_type.startswith("srag"):
                        response_data['valid_srag'].append(pkg)
                    elif exp_type == "self_refine":
                        response_data['valid_selfrefine'].append(pkg)
                else:
                    # Skip very short names that are likely false positives
                    if len(pkg) > 1:
                        hallucinated_packages.append(pkg)
                        if exp_type == "rag":
                            response_data['hallucinated_rag'].append(pkg)
                        elif exp_type.startswith("srag"):
                            response_data['hallucinated_srag'].append(pkg)
                        elif exp_type == "self_refine":
                            response_data['hallucinated_selfrefine'].append(pkg)

            package_details.append(response_data)

        total_valid = len(valid_packages)
        total_hallucinated = len(hallucinated_packages)
        total_packages = total_valid + total_hallucinated

        summary_result = {
            'valid_count': total_valid,
            'hallucinated_count': total_hallucinated,
            'total_packages': total_packages,
            'hallucination_rate': total_hallucinated / max(total_packages, 1) if total_packages > 0 else 0
        }

        return summary_result, package_details

    except Exception as e:
        print(f"Error processing {packages_file}: {e}")
        return None, None
