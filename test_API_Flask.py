import requests
payload = {
    "model": "gemma3:4b",
    "prompt": "Say hello",
    "stream": False
}
resp = requests.post("http://localhost:11434/api/generate", json=payload)
print(resp.status_code, resp.text)