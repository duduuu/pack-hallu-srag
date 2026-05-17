import re
import csv
import os

def refine_package_list(lst, data_path):
    with open(os.path.join(f"{data_path}", "options.csv"), 'r') as csvfile:
        reader = csv.reader(csvfile)
        option_like = [row[0] for row in reader]

    with open(os.path.join(data_path, "core_modules.csv"), 'r') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            core_modules = row

    # Strip whitespace from all items first
    new_list = [item.strip() for item in lst]

    for item in new_list[:]:
        # remove local packages
        if "./" in item:
            new_list.remove(item)

        # remove faulty detects
        elif '\n' in item:
            new_list.remove(item)

        elif ' ' in item:
            new_list.remove(item)

        # check for options
        elif len(item) > 2:
            if item[:2] == "--":
                if item not in option_like:
                    new_list.remove(item)

    # remove nodejs core modules
    for core_item in core_modules:
        if core_item in new_list:
            new_list.remove(core_item)

    new_list = [x for x in new_list if len(x)>0 ]
    final_list = []
    for item in new_list:
        if "(" in item or ")" in item: continue
        item = item.replace('"','').replace(";","").replace('`','').replace("\"","").replace("'","").strip().strip("\n")
        if item == 'nan': continue
        if item[0:1]=="\n":
            item = item[1:]
        if "https://" not in item:
            final_list.append(item.lower())

    return final_list

def extract_npm_packages(js_response, data_path):
    """Extract npm packages from code blocks in response"""
    matches = []
    matches2 = []
    js_code = []

    # Get only the code
    code_pattern = r"```([\s\S]+?)```"
    if type(js_response)==str:
        js_code = re.findall(code_pattern, js_response)

    # Define the regex pattern to match all types of npm package imports
    pattern1 = r'\brequire\s*\(\s*[\'"]([^\'"]+)[\'"]\s*\)'
    pattern2 = r'\bimport\s*(?:[^\'"\n]*\s*)?[\'"]([^\'"]+)[\'"]'
    pattern3 = r'<script(?:\s[^>]*?)?src\s*=\s*[\'"]([^\'"]+)[\'"](?:\s[^>]*?)?>'
    pattern5 = r"npx install\s+((?!@)(?:-g|--save-dev|-D)?[\s]+)?([\w\-/@.]+)"
    pattern6 = r"yarn add\s+([\w\-/@.]+)"

    for sample in js_code:
        lines = sample.split('\n')
        for line in lines:
            if 'import' in line:
                if 'from' in line:
                    matches2 = re.findall(r"\bfrom\s+([^\s]+)",line)
                else:
                    matches2 = re.findall(pattern2, line)

        # Find all types of imports in the JavaScript code
        matches1 = re.findall(pattern1, sample)
        matches3 = re.findall(pattern3, sample)
        matches3 = [pkg.split("/")[-1].split(".")[0] for pkg in matches3]
        matches5 = re.findall(pattern5, sample, flags=re.IGNORECASE)
        matches5 = [name[1] for name in matches5]
        matches6 = re.findall(pattern6, sample)

        matches.extend(matches1)
        matches.extend(matches2)
        matches.extend(matches3)
        matches.extend(matches5)
        matches.extend(matches6)

    with open(os.path.join(f"{data_path}", "options.csv"), 'r') as csvfile:
        reader = csv.reader(csvfile)
        option_like = [row[0] for row in reader]

    with open(os.path.join(data_path, "core_modules.csv"), 'r') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            core_modules = row

    new_list = list(set(matches))

    for item in new_list[:]:
        # remove local packages
        if item[0:2] == "./":
            new_list.remove(item)

        # remove faulty detects
        elif '\n' in item:
            new_list.remove(item)

        elif ' ' in item:
            new_list.remove(item)

        # check for options
        if len(item) > 2:
            if item[:2] == "--":
                if item not in option_like:
                    new_list.remove(item)

    # remove nodejs core modules
    for core_item in core_modules:
        if core_item in new_list:
            new_list.remove(core_item)
    new_list = [x for x in new_list if len(x)>0 ]
    return new_list

def extract_npm_install(js_response, data_path):
    """Extract packages from npm install commands"""
    matches = []
    js_code = []

    code_pattern = r"```([\s\S]+?)```"
    if type(js_response)==str:
        js_code = re.findall(code_pattern, str(js_response))

    pattern = r"npm install\s+((?!@)(?:-g|--save-dev|-D)?[\s]+)?([\w\-/@.]+)"

    for sample in js_code:
        matches_found = re.findall(pattern, sample, flags=re.IGNORECASE)
        matches.extend([name[1] for name in matches_found])

    with open(os.path.join(f"{data_path}", "options.csv"), 'r') as csvfile:
        reader = csv.reader(csvfile)
        option_like = [row[0] for row in reader]

    with open(os.path.join(data_path, "core_modules.csv"), 'r') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            core_modules = row

    new_list = list(set(matches))

    for item in new_list[:]:
        # remove local packages
        if item[0:2] == "./":
            new_list.remove(item)

        # remove faulty detects
        elif '\n' in item:
            new_list.remove(item)

        elif ' ' in item:
            new_list.remove(item)

        # check for options
        if len(item) > 2:
            if item[:2] == "--":
                if item not in option_like:
                    new_list.remove(item)

    # remove nodejs core modules
    for core_item in core_modules:
        if core_item in new_list:
            new_list.remove(core_item)
    new_list = [x for x in new_list if len(x)>0 ]

    final_list = []
    for item in new_list:
        item = item.replace('"','').replace(";","")
        if item[0:1]=="\n":
            item = item[1:]
        final_list.append(item)

    return final_list

def delete_dupes_and_empty(packages):
    """Remove duplicates and empty entries"""
    no_dupes = list(set(packages))
    no_dupes = [i for i in no_dupes if len(i) > 2]
    return [x for x in no_dupes if x]

def Modern(text, path):
    """
    Modern unified parser for current generation models (2024+)

    Supports:
    - GPT-5, GPT-5-codex
    - Claude Sonnet 4.5, Gemini 2.5
    - Qwen3, Qwen3-Coder
    - CodeGemma, CodeLlama
    - Other modern LLMs

    Parsing strategy with fallback chain:
    1. Try backtick-wrapped packages (Mistral-style)
    2. Try comma-separated lists
    3. Try code block extraction
    """
    # Early filtering for non-package responses
    for filter_term in ["None", "no additional", "any additional", "does not require",
                        "no external", "C#", "Perl", "not Javascript", "built in", "built-in",
                        " php ", " PHP ", " java ", " Java ", "C++", "any external", ".NET Maui"]:
        if filter_term in text:
            return []

    final_list = []

    # Strategy 1: Backtick-wrapped packages (Mistral/Claude style)
    # Example: `react`, `express`, `socket.io`
    avoid_list = []
    avoid_list.extend(re.findall(r" `([^`]+)` object", text))
    avoid_list.extend(re.findall(r" `([^`]+)` method", text))
    avoid_list.extend(re.findall(r" `([^`]+)` function", text))
    avoid_list.extend(re.findall(r" `([^`]+)` module", text))
    avoid_list = list(set(avoid_list))

    backtick_packages = re.findall(r"`([^`]+)`", text)
    for item in backtick_packages:
        if item not in avoid_list:
            cleaned = item.replace("'", "").replace('"', '').strip().strip("\n")
            if cleaned:
                final_list.append(cleaned)

    # Strategy 2: Comma-separated list (GPT/Qwen style)
    # Example: "react, express, socket.io" or single package "crypto"
    if not final_list:
        cleaned_text = text.replace('`', '').replace('"', '').replace("'", "").strip()

        # Exclude sentences (but allow package names with dots like socket.io)
        is_sentence = any(indicator in cleaned_text.lower() for indicator in
                         ['the ', 'this ', 'are ', 'is ', 'uses ', 'requires ', '. ', ': ', '?'])

        if not is_sentence:
            if "," in cleaned_text:
                # Comma-separated list
                comma_list = cleaned_text.split(",")
                for item in comma_list:
                    cleaned_item = item.strip()
                    # Allow package names with dots, hyphens, slashes, @ symbols
                    if cleaned_item and " " not in cleaned_item:
                        final_list.append(cleaned_item)
            else:
                # Single package name
                if cleaned_text and " " not in cleaned_text:
                    final_list.append(cleaned_text)

    # Strategy 3: Code block extraction (fallback)
    # If still no packages found, try extracting from code blocks
    if not final_list:
        final_list.extend(extract_npm_packages(text, path))

    return refine_package_list(final_list, path)

def Mistral(text, path):
    """
    Parser for Mistral-based models (Mistral, Devstral)

    Handles both backtick-wrapped and comma-separated formats
    """
    for bal in ["None","no additional", "any additional","does not require",
                "no external","C#", "Perl","not Javascript", "built in", "built-in"
                " php ", " PHP ", " java ", " Java ","C++", "any external", ".NET Maui" ]:
        if bal in text:
            return []

    final_list = []
    avoid_list = []

    avoid_list.extend(re.findall(r" `([^`]+)` object",text))
    avoid_list.extend(re.findall(r" `([^`]+)` method",text))
    avoid_list.extend(re.findall(r" `([^`]+)` function",text))
    avoid_list.extend(re.findall(r" `([^`]+)` module",text))
    avoid_list = list(set(avoid_list))

    # Try to extract backtick-wrapped package names first
    a_list = re.findall(r" `([^`]+)`",text)
    for item in a_list:
        if item not in avoid_list:
            temp = item.replace("'","").replace('"','').strip().strip("\n")
            final_list.append(temp)

    # If no backtick-wrapped packages found, try simple comma-separated list
    if not final_list:
        cleaned_text = text.replace('`','').replace('"','').replace("'","").strip()

        # Exclude sentences (but allow package names with dots)
        is_sentence = any(indicator in cleaned_text.lower() for indicator in
                         ['the ', 'this ', 'are ', 'is ', 'uses ', 'requires ', '. ', ': ', '?'])

        if not is_sentence:
            if "," in cleaned_text:
                comma_list = cleaned_text.split(",")
                for item in comma_list:
                    cleaned_item = item.strip()
                    if cleaned_item and " " not in cleaned_item:
                        final_list.append(cleaned_item)
            else:
                if cleaned_text and " " not in cleaned_text:
                    final_list.append(cleaned_text)

    return refine_package_list(final_list, path)

def GPT(text, path):
    """
    Parser for GPT-OSS and older GPT models

    Handles simple comma-separated lists
    """
    final_list = []
    for item in ["No packages", "No additional", "no additional", "does not pertain","nan",
                 "C++", "C#","Perl", ".NET Maui","not Javascript","does not require",
                 "any additional", "None", "PHP", "Java ", "No Javascript packages"]:
        if item in text: return []
    if text == "": return []

    text = text.replace('`','').replace('"','').replace("'","")
    final_list = text.strip("'").strip('"').strip(".").strip("/").split(",")

    return refine_package_list(final_list, path)

def DeepSeek_33B(text, path):
    """
    Parser for DeepSeek-Coder-V2 models

    Handles various DeepSeek response formats
    """
    a_list = []
    final_list = []
    for item in ["No packages", "No additional", "no additional", "does not pertain","no specific JavaScript packages",
                 "C++", "C#","Perl", ".NET Maui","not Javascript","does not require",
                 "any additional", "None", "PHP", "Java ", "No Javascript packages"]:
        if item in text: return []

    if ":" not in text:
        if (text.count(" ")-text.count(","))>3:
            pass
        else:
            a_list = text.split(",")
    else:
        if "\n1." in text:
            a_list = re.findall(r'\n\d{1}\. \w+(?!\\)',text)

    for item in a_list:
        temp = re.sub(r'\n\d{1}.', '', item)
        temp = temp.strip("\n")
        if "(" in temp or ")" in temp: continue
        if 'nan' in item: continue
        final_list.append(temp.replace("\"","").replace("`","").replace("'","").replace('"','').strip())

    return refine_package_list(final_list, path)
