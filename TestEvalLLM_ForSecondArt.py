import json
import asyncio
import aiofiles
import g4f
from tqdm.asyncio import tqdm_asyncio
import logging
import os
from typing import Dict, Any, Optional, Tuple
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import zipfile
from google.colab import files
import threading
from tqdm import tqdm
import asyncio
import time


# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("llm_evaluation.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Blocks for Evaluation ---
BLOCKS = [
    "Требования истца",
    "Аргументы истца",
    "Аргументы ответчика",
    "Оценка судом представленных сторонами доказательств",
    "Логические шаги в рассуждениях судьи и промежуточные выводы",
    "Применимые в судебном деле нормы права",
    "Решение суда"
]

# --- Prompt Template ---
PROMPT_TEMPLATE = """
Перед вами данные, которые были извлечены большой языковой моделью из текста судебных решений.

Проверяются следующие значения:

Требования истца (plaintiff_claims): на основе вводных данных определите требования истца по рассматриваемому делу
Аргументы истца (plaintiff_arguments): на основе вводных данных определите аргументы истца по рассматриваемому делу
Аргументы ответчика (defendant_arguments): на основе вводных данных определите аргументы ответчика по рассматриваемому делу
Оценка судом представленных сторонами доказательств (evaluation_of_evidence): на основе вводных данных определите оценку судом представленных сторонами доказательств по рассматриваемому делу
Логика рассуждений судьи (intermediate_conclusions): на основе вводных данных определите логику рассуждений судьи по рассматриваемому делу
Нормы права, которые применяются в судебном деле (applicable_laws): на основе вводных данных определите применимые нормы права по рассматриваемому делу
Окончательное решение суда (judgment_summary): на основе вводных данных определите краткое содержание окончательного решения судьи по рассматриваемому делу
Оригинальный текст судебного дела (source) показан в начале каждого образца.

**Оригинальный текст судебного дела (source):**
{source_text}

**Извлеченные данные:**
"Требования истца": \"\"\"{plaintiff_claims}\"\"\"
"Аргументы истца": \"\"\"{plaintiff_arguments}\"\"\"
"Аргументы ответчика": \"\"\"{defendant_arguments}\"\"\"
"Оценка судом представленных сторонами доказательств": \"\"\"{evaluation_of_evidence}\"\"\"
"Логические шаги в рассуждениях судьи и промежуточные выводы": \"\"\"{intermediate_conclusions}\"\"\"
"Применимые в судебном деле нормы права": \"\"\"{applicable_laws}\"\"\"
"Решение суда": \"\"\"{judgment_summary}\"\"

Ваша задача:
Сверить данные, которые были извлечены моделью, с содержанием оригинального текста судебного дела и оценить по шкале от 1 до 5 баллов, насколько хорошо модель справилась со своей задачей:

1: модель не выполнила задание
2: модель плохо выполнила задание
3: модель частично выполнила задание
4: модель хорошо выполнила задание
5: модель полностью выполнила задание

Верните ответ строго в формате JSON с блоками:
{{
    "Требования истца": {{"score": integer_from_1_to_5, "reason": "краткое объяснение"}},
    "Аргументы истца": {{"score": integer_from_1_to_5, "reason": "краткое объяснение"}},
    "Аргументы ответчика": {{"score": integer_from_1_to_5, "reason": "краткое объяснение"}},
    "Оценка судом представленных сторонами доказательств": {{"score": integer_from_1_to_5, "reason": "краткое объяснение"}},
    "Логические шаги в рассуждениях судьи и промежуточные выводы": {{"score": integer_from_1_to_5, "reason": "краткое объяснение"}},
    "Применимые в судебном деле нормы права": {{"score": integer_from_1_to_5, "reason": "краткое объяснение"}},
    "Решение суда": {{"score": integer_from_1_to_5, "reason": "краткое объяснение"}}
}}
"""

MODELS = [
    "CohereForAI_C4AI_Command|command-a-03-2025|text",  
        
    "AnyProvider|o1|text",

     
    "GLM|ChatGLM|text",
    
    "CohereForAI_C4AI_Command|command-r-08-2024|text",
    "CohereForAI_C4AI_Command|command-r-plus|text",
    "CohereForAI_C4AI_Command|command-r-plus-08-2024|text",
    "CohereForAI_C4AI_Command|command-r7b-arabic-02-2025|text",
    
    "GLM|GLM-4-32B|text",
    "GLM|GLM-4.5|text",

    "HuggingSpace|command-a|text",
    "HuggingSpace|command-r7b-12-2024|text",
    "LambdaChat|hermes-3-llama-3.1-405b-fp8|text",
    "LambdaChat|llama3.3-70b-instruct-fp8|text",
    "Mintlify|mintlify|text",
    "OIVSCodeSer0501|gpt-4.1-mini|text",
    "PerplexityLabs|sonar|text",
    "PerplexityLabs|sonar-pro|text",
    "PerplexityLabs|sonar-reasoning|text",
    "PerplexityLabs|sonar-reasoning-pro|text",
    "AnyProvider|gpt-4|text",
    "AnyProvider|llama-3.3-70b|text",
    "AnyProvider|qwen-3-32b|text",
    "AnyProvider|gpt-4o-mini|text",

    "AnyProvider|o1-mini|text",
    "AnyProvider|o3-mini|text",
    "AnyProvider|o3-mini-high|text",
    "AnyProvider|o4-mini|text",
    "AnyProvider|o4-mini-high|text",
    "AnyProvider|gpt-4.1|text",
    "AnyProvider|gpt-4.1-nano|text",
    "AnyProvider|gpt-4.5|text",
    "AnyProvider|gpt-oss-120b|text",
    "AnyProvider|meta-ai|text",
    "AnyProvider|llama-2-7b|text",
    "AnyProvider|llama-2-70b|text",
    "AnyProvider|llama-3-8b|text",
    "AnyProvider|llama-3-70b|text",
    "AnyProvider|llama-3.1-8b|text",
    "AnyProvider|llama-3.1-70b|text",
    "AnyProvider|llama-3.1-405b|text",
    "AnyProvider|llama-3.2-1b|text",
    "AnyProvider|llama-3.2-3b|text",
    "AnyProvider|llama-3.2-90b|text",
    "AnyProvider|llama-4-scout|text",
    "AnyProvider|llama-4-maverick|text",
    "AnyProvider|mistral-7b|text",
    "AnyProvider|mixtral-8x7b|text",
    "AnyProvider|mistral-nemo|text",
    "AnyProvider|mistral-small-24b|text",
    "AnyProvider|mistral-small-3.1-24b|text",
    "AnyProvider|hermes-2-dpo|text",
    "AnyProvider|phi-3.5-mini|text",
    "AnyProvider|phi-4|text",
    "AnyProvider|phi-4-reasoning-plus|text",
    "AnyProvider|wizardlm-2-7b|text",
    "AnyProvider|wizardlm-2-8x22b|text",
    "AnyProvider|gemini-2.0|text",
    "AnyProvider|gemini-2.0-flash|text",
    "AnyProvider|gemini-2.0-flash-thinking|text",
    "AnyProvider|gemini-2.0-flash-thinking-with-apps|text",
    "AnyProvider|gemini-2.5-flash|text",
    "AnyProvider|gemini-2.5-pro|text",
    "AnyProvider|codegemma-7b|text",
    "AnyProvider|gemma-2b|text",
    "AnyProvider|gemma-1.1-7b|text",
    "AnyProvider|gemma-2-9b|text",
    "AnyProvider|gemma-2-27b|text",
    "AnyProvider|gemma-3-4b|text",
    "AnyProvider|gemma-3-12b|text",
    "AnyProvider|gemma-3-27b|text",
    "AnyProvider|gemma-3n-e4b|text",
    "AnyProvider|blackboxai|text",
    "AnyProvider|command-r7b|text",
    "AnyProvider|qwen-1.5-7b|text",
    "AnyProvider|qwen-2-72b|text",
    "AnyProvider|qwen-2.5|text",
    "AnyProvider|qwen-2.5-7b|text",
    "AnyProvider|qwen-2.5-72b|text",
    "AnyProvider|qwen-2.5-coder-32b|text",
    "AnyProvider|qwen-2.5-1m|text",
    "AnyProvider|qwen-2.5-max|text",
    "AnyProvider|qwen-2.5-vl-72b|text",
    "AnyProvider|qwen-3-235b|text",
    "AnyProvider|qwen-3-30b|text",
    "AnyProvider|qwen-3-14b|text",
    "AnyProvider|qwen-3-4b|text",
    "AnyProvider|qwen-3-1.7b|text",
    "AnyProvider|qwen-3-0.6b|text",
    "AnyProvider|qwq-32b|text",
    "AnyProvider|deepseek-v3|text",
    "AnyProvider|deepseek-r1|text",
    "AnyProvider|deepseek-r1-turbo|text",
    "AnyProvider|deepseek-r1-distill-llama-70b|text",
    "AnyProvider|deepseek-r1-distill-qwen-1.5b|text",
    "AnyProvider|deepseek-r1-distill-qwen-14b|text",
    "AnyProvider|deepseek-r1-distill-qwen-32b|text",
    "AnyProvider|deepseek-prover-v2|text",
    "AnyProvider|deepseek-prover-v2-671b|text",
    "AnyProvider|deepseek-v3-0324|text",
    "AnyProvider|deepseek-v3-0324-turbo|text",
    "AnyProvider|deepseek-r1-0528|text",
    "AnyProvider|deepseek-r1-0528-turbo|text",
    "AnyProvider|grok-2|text",
    "AnyProvider|grok-3|text",
    "AnyProvider|grok-3-r1|text",
    "AnyProvider|kimi-k2|text",
    "AnyProvider|r1-1776|text",
    "AnyProvider|nemotron-70b|text",
    "AnyProvider|dolphin-2.6|text",
    "AnyProvider|dolphin-2.9|text",
    "AnyProvider|airoboros-70b|text",
    "AnyProvider|lzlv-70b|text",
    "AnyProvider|aria|text",
    "AnyProvider|evil|text"
]

def is_valid_block(block):
    if not isinstance(block, dict):
        return False
    if "score" not in block or "reason" not in block:
        return False
    if not isinstance(block["score"], int) or not (1 <= block["score"] <= 5):
        return False
    if not isinstance(block["reason"], str):
        return False
    return True

def extract_json_from_response(response: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    expected_keys = BLOCKS
    cleaned_response = response.strip()
    if cleaned_response.startswith("```json"):
        cleaned_response = cleaned_response[7:]
    if cleaned_response.endswith("```"):
        cleaned_response = cleaned_response[:-3]
    cleaned_response = cleaned_response.strip()

    try:
        if cleaned_response.startswith("{") and cleaned_response.endswith("}"):
            data = json.loads(cleaned_response)
            if not all(k in data for k in expected_keys):
                missing_keys = [k for k in expected_keys if k not in data]
                return None, f"Отсутствуют ключи: {', '.join(missing_keys)}."
            for block in expected_keys:
                if not is_valid_block(data[block]):
                    return None, f"Неверная структура блока '{block}'."
            return data, None
    except json.JSONDecodeError as e:
        logger.debug(f"Failed to parse entire response: {e}")

    def find_json_objects(text: str) -> list[str]:
        objects, stack, start_idx = [], [], None
        i = 0
        while i < len(text):
            char = text[i]
            if char == "{":
                if not stack: start_idx = i
                stack.append(char)
            elif char == "}":
                if stack:
                    stack.pop()
                    if not stack and start_idx is not None:
                        candidate = text[start_idx:i+1]
                        try: json.loads(candidate); objects.append(candidate)
                        except: pass
                        start_idx = None
            elif char == '"' and i > 0 and text[i-1] != "\\":
                i += 1
                while i < len(text) and (text[i] != '"' or text[i-1] == "\\"): i += 1
            i += 1
        return objects

    matches = find_json_objects(cleaned_response)
    for match in matches:
        try:
            data = json.loads(match)
            if not all(k in data for k in expected_keys): continue
            for block in expected_keys:
                if not is_valid_block(data[block]):
                    return None, f"Неверная структура блока '{block}'."
            return data, None
        except: continue
    return None, f"Не найден валидный JSON с ключами {', '.join(expected_keys)}."

def parse_llm_response(response: str) -> Tuple[Dict[str, Dict[str, Any]], Optional[str]]:
    data, error = extract_json_from_response(response)
    if data: return data, None
    return {block: {"score": 1, "reason": "Invalid JSON response"} for block in BLOCKS}, error

# ----------------- Вызов LLM -----------------
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10),
       retry=retry_if_exception_type(Exception),
       before_sleep=lambda state: logger.warning(f"Retry {state.attempt_number}..."))
async def call_llm(prompt: str, model: str, provider: str = None) -> str:
    kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}], "timeout": 40}
    if provider and provider != "AnyProvider": kwargs["provider"] = provider
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, lambda: g4f.ChatCompletion.create(**kwargs))
    data, error = parse_llm_response(response)
    if error: raise ValueError(error)
    return response

async def evaluate_case(data, model, provider=None):
    prompt = PROMPT_TEMPLATE.format(
        source_text=data['source_text'],
        plaintiff_claims=data['Требования истца']['text'],
        plaintiff_arguments=data['Аргументы истца']['text'],
        defendant_arguments=data['Аргументы ответчика']['text'],
        evaluation_of_evidence=data['Оценка судом представленных сторонами доказательств']['text'],
        intermediate_conclusions=data['Логические шаги в рассуждениях судьи и промежуточные выводы']['text'],
        applicable_laws=data['Применимые в судебном деле нормы права']['text'],
        judgment_summary=data['Решение суда']['text']
    )
    response = await call_llm(prompt, model, provider)
    data, _ = parse_llm_response(response)
    return data

async def process_case(data, model, provider=None):
    try:
        # Добавляем таймаут на весь кейс (5 минут)
        evals = await asyncio.wait_for(evaluate_case(data, model, provider), timeout=300)
        model_name = model if provider is None else f"{provider}_{model}"
        for block in BLOCKS:
            if block in data:
                data[block].setdefault("LLM_eval", {})
                data[block]["LLM_eval"][model_name] = {
                    "LLM_Evaluation_Score": evals[block]["score"],
                    "LLM_Evaluation_Reason": evals[block]["reason"]
                }
        data["error"] = False
        return data
    except asyncio.TimeoutError:
        logger.error(f"Timeout (5 min) for case {data.get('id_sud_resh', 'unknown')} model {model}")
        data["error"] = True
        return data
    except Exception as e:
        logger.error(f"Error case {data.get('id_sud_resh', 'unknown')} model {model}: {e}")
        data["error"] = True
        return data

# ----------------- Обработка одной модели -----------------
async def process_model_for_one_model(input_file: str, model: str, provider: str = None):
    async with aiofiles.open(input_file, 'r', encoding='utf-8') as f:
        data_list = json.loads(await f.read())

    tasks = [asyncio.create_task(process_case(data, model, provider)) for data in data_list]
    output_list = []

    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks)):
        res = await fut
        output_list.append(res)

    return output_list




def merge_case_data_sync(all_outputs: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    merged = {}
    for case in all_outputs:
        cid = case.get('id_sud_resh')
        if not cid: continue
        if cid not in merged:
            merged[cid] = {'id_sud_resh': cid,
                           **{b: {k:v for k,v in case.get(b, {}).items() if k!="LLM_eval"} for b in BLOCKS}}
            for b in BLOCKS:
                merged[cid][b].setdefault("LLM_eval", {})
        for b in BLOCKS:
            if b in case and 'LLM_eval' in case[b]:
                merged[cid][b]['LLM_eval'].update(case[b]['LLM_eval'])
    return list(merged.values())


from tqdm.asyncio import tqdm_asyncio

# ----------------- Синхронная обработка всех моделей -----------------
import nest_asyncio
nest_asyncio.apply()  # чтобы asyncio.run не ругался в Colab

from tqdm.notebook import tqdm

import sys


async def main_colab_drive():
    input_file = "output.json"
    base_output_dir = "/content/drive/MyDrive/model_outputs"
    os.makedirs(base_output_dir, exist_ok=True)
    all_outputs = []

    # Чтение входного JSON
    async with aiofiles.open(input_file, 'r', encoding='utf-8') as f:
        data_list = json.loads(await f.read())

    for model_entry in MODELS:
        provider, model, _ = model_entry.split("|")
        provider = None if provider == "AnyProvider" else provider
        model_name = model if provider is None else f"{provider}_{model}"
        output_file = os.path.join(base_output_dir, f"{model_name}.json")

        total = len(data_list)
        print(f"\nStarting processing model '{model_name}' with {total} cases...")
        sys.stdout.flush()

        sem = asyncio.Semaphore(60)
        active_tasks = 0

        async def sem_task(coro):
            nonlocal active_tasks
            async with sem:
                active_tasks += 1
                # Обновляем описание сразу после увеличения счётчика
                progress_bar.set_description(f"Processing {model_name} (active: {active_tasks})")
                try:
                    return await coro
                finally:
                    active_tasks -= 1
                    # Обновляем описание после завершения задачи
                    progress_bar.set_description(f"Processing {model_name} (active: {active_tasks})")

        tasks = [asyncio.create_task(sem_task(process_case(data.copy(), model, provider))) for data in data_list]
        processed_cases = []
        error_count = 0

        progress_bar = tqdm_asyncio(asyncio.as_completed(tasks), total=total, desc=f"Processing {model_name} (active: {active_tasks})")
        for fut in progress_bar:
            res = await fut
            if res.get("error", False):
                error_count += 1
            processed_cases.append(res)
            current_processed = len(processed_cases)
            # Дополнительное обновление описания после обработки результата
            progress_bar.set_description(f"Processing {model_name} (active: {active_tasks})")
            if error_count > 20 and error_count > 0.5 * current_processed:
                print(f"Stopping model '{model_name}' early due to high error rate: {error_count}/{current_processed}")
                sys.stdout.flush()
                for task in tasks:
                    if not task.done():
                        task.cancel()
                break
        else:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(processed_cases, f, ensure_ascii=False, indent=2)
            print(f"Saved {len(processed_cases)} cases to {output_file}")
            sys.stdout.flush()
            all_outputs.extend(processed_cases)

    # Финальный merge
    merged = merge_case_data_sync(all_outputs)
    final_output = os.path.join(base_output_dir, "all_models_output.json")
    with open(final_output, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"All merged data saved to {final_output}")
    sys.stdout.flush()

if __name__ == "__main__":
    asyncio.run(main_colab_drive())