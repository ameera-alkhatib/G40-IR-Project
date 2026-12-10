import json, base64, hashlib, os

SRC = "/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/wiki2"
DST = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/amiraalkhatib/data/wiki2"

def decrypt(text, password):
    if not password:
        return text
    data = base64.b64decode(text)
    key = hashlib.sha256(password.encode()).digest()
    key = (key * (len(data) // len(key) + 1))[:len(data)]
    return bytes(a ^ b for a, b in zip(data, key)).decode("utf-8")

for split in ["test", "validation"]:
    # queries: decrypt question and answer
    n = 0
    with open(f"{SRC}/{split}_queries_wiki2.jsonl") as fin, open(f"{DST}/{split}_queries_wiki2.jsonl", "w") as fout:
        for line in fin:
            r = json.loads(line)
            r["question"] = decrypt(r["question"], r["canary"])
            r["answer"] = decrypt(r["answer"], r["canary"])
            fout.write(json.dumps(r) + "\n"); n += 1
    print(f"{split} queries: {n}")

    # qrels: decrypt doc_id
    n = 0
    with open(f"{SRC}/{split}_qrels_wiki2.jsonl") as fin, open(f"{DST}/{split}_qrels_wiki2.jsonl", "w") as fout:
        for line in fin:
            r = json.loads(line)
            r["doc_id"] = decrypt(r["doc_id"], r["canary"])
            fout.write(json.dumps(r) + "\n"); n += 1
    print(f"{split} qrels: {n}")

print("example qrel:", open(f"{DST}/test_qrels_wiki2.jsonl").readline().strip())
