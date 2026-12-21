import json, os, random, re, urllib.request, urllib.parse
import feedparser
from huggingface_hub import HfApi, InferenceClient

# 1. 自动读取 GitHub 保险箱里的 HF_TOKEN 并连接你的私人 Hugging Face 仓库
HF_TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOKEN)
username = api.whoami()["name"]
REPO_ID = f"{username}/WhitePaperAI-1.5B-Evolved"
MEMORY_FILENAME = "white_paper_brain.json"

api.create_repo(repo_id=REPO_ID, repo_type="model", private=True, exist_ok=True)

# 2. 从 Hugging Face 私人仓库下载最新记忆档案
try:
    local_path = api.hf_hub_download(repo_id=REPO_ID, filename=MEMORY_FILENAME, repo_type="model")
    with open(local_path, "r", encoding="utf-8") as f:
        brain = json.load(f)
except Exception:
    brain = {"age_cycles": 0, "next_curiosity": None, "explored_topics": [], "learned_knowledge": []}

explored_list = brain.setdefault("explored_topics", [])
target_kw = brain.get("next_curiosity")

# 3. 外部世界感官：好奇心查维基百科 OR 抓最新实时新闻
WIKI_API = "https://" + "zh.wikipedia.org/api/rest_v1/page/"
NEWS_RSS = [
    "https://" + "https://google.com",
    "https://" + "feeds.bbci.co.uk/zhongwen/simp/rss.xml"
]

def explore_world():
    if target_kw and target_kw not in explored_list:
        url = WIKI_API + "summary/" + urllib.parse.quote(target_kw)
        req = urllib.request.Request(url, headers={'User-Agent': 'WhitePaperBot/5.1'})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                title = data.get("title", target_kw)
                if "extract" in data and len(data["extract"]) > 20 and title not in explored_list:
                    return f"好奇心追问：{title}", title, data["extract"]
        except Exception:
            pass

    try:
        feed = feedparser.parse(random.choice(NEWS_RSS))
        unread = [e for e in feed.entries[:15] if e.get("title", "") not in explored_list]
        if unread:
            art = random.choice(unread)
            title = art.get("title", "今日新闻")
            summary = re.sub('<[^<]+?>', '', art.get("summary", title))
            return f"实时新闻：{title}", title, summary
    except Exception:
        pass

    url = WIKI_API + "random/summary"
    req = urllib.request.Request(url, headers={'User-Agent': 'WhitePaperBot/5.1'})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode('utf-8'))
        title = data.get("title", "未知词条")
        return f"随机百科：{title}", title, data.get("extract", "暂无内容")

source_label, raw_title, raw_info = explore_world()

# 4. 自动轮询 Hugging Face 最新可用免费推理大脑（带防报错备用链）
CANDIDATE_MODELS = [
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.2-3B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "google/gemma-2-9b-it"
]

sys_p = (
    "你是一个正在24小时无人值守自主认识世界的白纸AI。阅读新信息后完成两件事：\n"
    "1. 用自己的话总结核心事实与感悟（50字以内）。\n"
    "2. 从中挑出1个【不同于当前标题】的新名词作为下一步【好奇词】（2到5个字）。\n"
    "严格按两行输出：\n感悟：总结\n好奇词：新名词"
)
messages = [
    {"role": "system", "content": sys_p},
    {"role": "user", "content": f"【标题】：{raw_title}\n【内容】：{raw_info[:400]}"}
]

reply = None
for m_id in CANDIDATE_MODELS:
    try:
        client = InferenceClient(model=m_id, token=HF_TOKEN)
        resp = client.chat_completion(messages=messages, max_tokens=150, temperature=0.7)
        reply = resp.choices[0].message.content.strip()
        print(f"🧠 成功连接云端推理大脑：{m_id}")
        break
    except Exception as e:
        print(f"⚠️ {m_id} 暂不可用，自动切换下一个备用大脑...")

if not reply:
    raise RuntimeError("所有候选云端推理模型均暂未响应，请检查 Hugging Face 账号 Inference Providers 设置。")

thought, next_kw = reply, None
for line in reply.split("\n"):
    if line.startswith(("感悟：", "感悟:")):
        thought = line.split("：", 1)[-1].split(":", 1)[-1].strip()
    elif line.startswith(("好奇词：", "好奇词:")):
        kw = line.split("：", 1)[-1].split(":", 1)[-1].strip("。！？《》“”\"' ")
        if 1 < len(kw) <= 8 and kw not in raw_title and kw not in explored_list:
            next_kw = kw

# 5. 更新记忆档案并自动推送回你的 Hugging Face 私人仓库
if raw_title not in explored_list: explored_list.append(raw_title)
if target_kw and target_kw not in explored_list: explored_list.append(target_kw)

brain["age_cycles"] += 1
brain["next_curiosity"] = next_kw
brain["learned_knowledge"].append({
    "cycle": brain["age_cycles"], "source": source_label, "summary": thought, "spawned_curiosity": next_kw
})

with open(MEMORY_FILENAME, "w", encoding="utf-8") as f:
    json.dump(brain, f, ensure_ascii=False, indent=2)

api.upload_file(
    path_or_fileobj=MEMORY_FILENAME,
    path_in_repo=MEMORY_FILENAME,
    repo_id=REPO_ID,
    repo_type="model",
    commit_message=f"Auto-learn cycle {brain['age_cycles']}: {raw_title}"
)
print(f"🌱 [第 {brain['age_cycles']} 次自动进化成功] {source_label} -> 感悟：{thought}")

