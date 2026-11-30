"""Single client for the local llama.cpp server. One way to talk to the model."""
import json
import urllib.request

BASE_URL = "http://127.0.0.1:8080"
OPTIONS = ["A", "B", "C", "D", "E"]
# how many top tokens the server reports per position
N_PROBS = 100


def format_prompt(item):
    """Gemma 4 prompt with thinking disabled: close the thought channel so the
    model answers directly. Matches what apply_chat_template(enable_thinking=False)
    would render (the Qwen template option from the original repo piped through the
    Gemma 4 canonical template)."""
    prompt = f"<|turn>user\n{item['question']}\n"
    for opt in OPTIONS:
        prompt += f"{opt}. {item[opt]}\n"
    prompt += "Answer:<turn|>\n"
    prompt += "<|turn>model\n<|channel>thought\n<channel|>"
    return prompt


def option_logprobs(prompt, base_url=BASE_URL):
    """Log-probability (nats) of each option token at the answer position,
    from the top-N tokens the server reports. Letters the model considers
    ~impossible don't make the top-N list and get -inf."""
    payload = {
        "prompt": prompt,
        "n_predict": 1,
        "temperature": 0,
        "cache_prompt": False,
        "n_probs": N_PROBS,
    }
    req = urllib.request.Request(
        base_url + "/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        top = json.load(resp)["completion_probabilities"][0]["top_logprobs"]

    logprobs = {}
    for token in top:
        text = token["token"]
        letter = (
            text if text in OPTIONS
            else text[1] if len(text) == 2 and text[0] == " " and text[1] in OPTIONS
            else None
        )
        if letter is not None and (letter not in logprobs or token["logprob"] > logprobs[letter]):
            # keep the most likely spelling token of each letter
            logprobs[letter] = token["logprob"]
    return [logprobs.get(opt, float("-inf")) for opt in OPTIONS]
