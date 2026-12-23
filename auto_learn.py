import json, os, random, re, urllib.request, urllib.parse
import feedparser
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. 连接你的私人 Hugging Face 仓库
HF_TOKEN = os.environ.get("HF_TOKEN")
api = HfApi(token=HF_TOKEN)
username = api.whoami()["name"]
REPO_ID = f"{username}/WhitePaperAI-1.5B-Evolved"
MEMORY_FILENAME = "white_paper_brain.json"

api.create_repo(repo_id=REPO_ID, repo_type="model", private=True, exist_ok=True)

# 2. 优先检查是否有你手动输入的临时学习课题，否则读取 target_topics.txt
manual_topic = os.environ.get("MANUAL_TOPIC", "").strip()
target_directions = []
if manual_topic:
    target_directions = [manual_topic]
    print(f"⚡ 收到主人手动指令，优先检索学习：【{manual_topic}】")
elif os.path.exists("target_topics.txt"):
    with open("target_topics.txt", "r", encoding="utf-8") as f:
        target_directions = [line.strip() for line in f if line.strip()]

# 3. 下载最新记忆档案
try:
    local_path = api.hf_hub_download(repo_id=REPO_ID, filename=MEMORY_FILENAME, repo_type="model")
    with open(local_path, "r", encoding="utf-8") as f:
        brain = json.load(f)
except Exception:
    brain = {"age_cycles": 0, "next_curiosity": None, "explored_topics": [], "learned_knowledge": []}

explored_list = brain.setdefault("explored_topics", [])
target_kw = brain.get("next_curiosity")

# 4. 智能探索引擎（修复完整的维基百科与新闻 RSS 接口）
WIKI_API = "https://" + "zh.wikipedia.org/api/rest_v1/page/"
NEWS_SEARCH_API = "https://" + "https://google.com"
BBC_RSS_API = "https://" + "feeds.bbci.co.uk/zhongwen/simp/rss.xml"

def fetch_wiki_summary(keyword, ignore_explored=False):
    url = WIKI_API + "summary/" + urllib.parse.quote(keyword)
    req = urllib.request.Request(url, headers={'User-Agent': 'WhitePaperBot/7.0'})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            title = data.get("title", keyword)
            if "extract" in data and len(data["extract"]) > 20:
                if ignore_explored or title not in explored_list:
                    return title, data["extract"]
    except Exception:
        pass
    return None, None

def explore_world():
    # 如果是主人手动输入的关键词，强制优先查维基百科精读，没查到再搜最新新闻
    if manual_topic:
        title, ext = fetch_wiki_summary(manual_topic, ignore_explored=True)
        if title:
            return f"主人指定学习({manual_topic})：{title}", title, ext

    # 定向学习模式（自动清单或手动新闻检索）
    if target_directions:
        chosen_topic = random.choice(target_directions)
        print(f"🎯 锁定学习方向：【{chosen_topic}】")
        
        if not manual_topic and target_kw and target_kw not in explored_list:
            title, ext = fetch_wiki_summary(target_kw)
            if title:
                return f"定向深挖({chosen_topic})：{title}", title, ext
                
        encoded_topic = urllib.parse.quote(chosen_topic)
        topic_rss = f"{NEWS_SEARCH_API}{encoded_topic}&hl=zh-CN&gl=MY&ceid=MY:zh-Hans"
        try:
            feed = feedparser.parse(topic_rss)
            unread = [e for e in feed.entries[:15] if e.get("title", "") not in explored_list]
            if unread:
                art = random.choice(unread)
                title = art.get("title", chosen_topic)
                summary = re.sub('<[^<]+?>', '', art.get("summary", title))
                return f"定向新闻({chosen_topic})：{title}", title, summary
        except Exception:
            pass

        title, ext = fetch_wiki_summary(chosen_topic)
        if title:
            return f"定向百科({chosen_topic})：{title}", title, ext

    # 自由探索模式
    if target_kw and target_kw not in explored_list:
        title, ext = fetch_wiki_summary(target_kw)
        if title:
            return f"自由追问：{title}", title, ext

    try:
        feed = feedparser.parse(BBC_RSS_API)
        unread = [e for e in feed.entries[:15] if e.get("title", "") not in explored_list]
        if unread:
            art = random.choice(unread)
            title = art.get("title", "今日新闻")
            summary = re.sub('<[^<]+?>', '', art.get("summary", title))
            return f"实时新闻：{title}", title, summary
    except Exception:
        pass

    url = WIKI_API + "random/summary"
    req = urllib.request.Request(url, headers={'User-Agent': 'WhitePaperBot/7.0'})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode('utf-8'))
        title = data.get("title", "未知词条")
        return f"随机百科：{title}", title, data.get("extract", "暂无内容")

source_label, raw_title, raw_info = explore_world()

# 5. 唤醒你的专属进化大脑进行思考总结
try:
    tokenizer = AutoTokenizer.from_pretrained(REPO_ID, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(REPO_ID, token=HF_TOKEN, dtype=torch.float32)
except Exception:
    FALLBACK_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL)
    model = AutoModelForCausalLM.from_pretrained(FALLBACK_MODEL, dtype=torch.float32)

sys_p = (
    "你是一个正在24小时无人值守自主学习的白纸AI。阅读新信息后完成两件事：\n"
    "1. 用自己的话总结核心事实与感悟（50字以内）。\n"
    "2. 从中挑出1个【不同于当前标题】的专业名词作为下一步【好奇词】（2到5个字）。\n"
    "严格按两行输出：\n感悟：总结\n好奇词：新名词"
)
messages = [
    {"role": "system", "content": sys_p},
    {"role": "user", "content": f"【标题】：{raw_title}\n【内容】：{raw_info[:400]}"}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=120, temperature=0.7, repetition_penalty=1.15)
reply = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

thought, next_kw = reply, None
for line in reply.split("\n"):
    if line.startswith(("感悟：", "感悟:")):
        thought = line.split("：", 1)[-1].split(":", 1)[-1].strip()
    elif line.startswith(("好奇词：", "好奇词:")):
        kw = line.split("：", 1)[-1].split(":", 1)[-1].strip("。！？《》“”\"' ")
        if 1 < len(kw) <= 8 and kw not in raw_title and kw not in explored_list:
            next_kw = kw

# 6. 更新记忆档案并推送回 Hugging Face 私人仓库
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
print(f"🌱 [第 {brain['age_cycles']} 次进化成功] {source_label} -> 感悟：{thought}")
