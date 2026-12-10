import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib"

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
t = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="cuda")
print(f"loaded in {time.time()-t:.0f}s, GPU memory {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

q = json.loads(open(f"{BASE}/data/wiki2/test_queries_wiki2.jsonl").readline())
messages = [{"role": "system", "content": "You are a helpful assistant. Answer with a single number."},
            {"role": "user", "content": q["question"]}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                 return_tensors="pt", return_dict=True).to("cuda")
t = time.time()
out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
answer = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print("QUESTION:", q["question"])
print("GOLD:    ", q["answer"])
print("QWEN:    ", answer)
print(f"generated in {time.time()-t:.1f}s")
