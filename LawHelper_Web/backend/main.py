
from pathlib import Path
import os, json, re
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
from underthesea import word_tokenize
from dotenv import load_dotenv

load_dotenv()

ROOT=Path(__file__).resolve().parents[1]
TREE_DIR=ROOT/"legal_tree"/"boluatlaodong2019"
PROCESSED=ROOT/"vector_database"/"processed"
EMBEDDING_MODEL_NAME="bkai-foundation-models/vietnamese-bi-encoder"
GEMINI_MODEL="gemini-3.8-flash"
SIMILARITY_THRESHOLD,TOP_K_VECTOR=0.50,3
FALLBACK_ANSWER="Không tìm thấy căn cứ pháp lý trong tập dữ liệu hoặc không đủ thông tin để trả lời"
app=FastAPI(title="LawHelper API",version="1.0.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

class ChatRequest(BaseModel):
    message:str=Field(min_length=1,max_length=10000)

def path_to_text(path):
    if isinstance(path,list):
        parts=[]
        for item in path:
            if isinstance(item,dict):
                label=" ".join(str(item.get(k,"")).strip() for k in ("type","number","title") if item.get(k) not in (None,""))
                if label: parts.append(label)
            elif item: parts.append(str(item))
        return " > ".join(parts)
    return str(path or "")

def load_resources():
    api_key=os.getenv("GEMINI_API_KEY","").strip()
    if not api_key: raise RuntimeError("Chưa cấu hình biến môi trường GEMINI_API_KEY.")
    client=genai.Client(api_key=api_key)
    embedding_model=SentenceTransformer(EMBEDDING_MODEL_NAME)
    docs=[]
    for fp in sorted(TREE_DIR.glob("*.json")):
        try: data=json.loads(fp.read_text(encoding="utf-8"))
        except Exception: continue
        if isinstance(data,dict) and isinstance(data.get("nodes"),list):
            md,nodes=data.get("metadata") or {},data["nodes"]
        elif isinstance(data,list): md,nodes={},data
        else: continue
        rows=[]
        for n in nodes:
            if not isinstance(n,dict): continue
            content=str(n.get("content") or "").strip()
            summary=str(n.get("summary") or "").strip()
            searchable=content or summary
            if searchable:
                rows.append({"file_name":fp.name,"metadata":md,"node_id":n.get("node_id"),
                    "type":str(n.get("type") or ""),"number":str(n.get("number") or ""),
                    "title":str(n.get("title") or ""),"path":path_to_text(n.get("path")),
                    "summary":summary,"content":content,"searchable":searchable})
        docs.append({"file_name":fp.name,"metadata":md,"nodes":rows})
    if not docs: raise RuntimeError("Không nạp được cây JSON pháp luật nào.")
    cp=PROCESSED/"chunks.json"; ep=PROCESSED/"embeddings.npy"; mp=PROCESSED/"manifest.json"
    chunks=json.loads(cp.read_text(encoding="utf-8"))
    if isinstance(chunks,dict):
        chunks=next((chunks[k] for k in ("chunks","records","items","data") if isinstance(chunks.get(k),list)),[])
    if not isinstance(chunks,list): raise RuntimeError("Không nhận diện được schema chunks.json.")
    embeddings=np.load(ep,allow_pickle=False)
    manifest=json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    if manifest.get("model_name") and manifest["model_name"]!=EMBEDDING_MODEL_NAME:
        raise RuntimeError("Embedding model không khớp manifest.")
    if manifest.get("chunks") is not None and int(manifest["chunks"])!=len(chunks):
        raise RuntimeError("Số chunks không khớp manifest.")
    if embeddings.ndim!=2 or len(chunks)!=embeddings.shape[0] or not np.isfinite(embeddings).all():
        raise RuntimeError("Dữ liệu embeddings/chunks không hợp lệ hoặc không khớp.")
    if embeddings.shape[1]!=embedding_model.get_sentence_embedding_dimension():
        raise RuntimeError("Kích thước embedding không khớp mô hình.")
    return client,embedding_model,docs,chunks,embeddings

try:
    client,embedding_model,law_documents,chunks,embeddings=load_resources()
    INIT_ERROR=None
except Exception as e:
    client=embedding_model=law_documents=chunks=embeddings=None
    INIT_ERROR=str(e)

def llm(prompt,temperature=0.0):
    r=client.models.generate_content(model=GEMINI_MODEL,contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature))
    return (r.text or "").strip()

def retrieve_legal_context(query):
    base=next((d for d in law_documents
        if d["file_name"].lower().startswith("luatlaodong2019")),None)
    candidates=[]; base_nodes=[]
    if base:
        base_nodes=[{"node_id":n["node_id"],"type":n["type"],"number":n["number"],
            "title":n["title"],"path":n["path"],"content":n["searchable"]} for n in base["nodes"]]
    for d in law_documents:
        m=d["metadata"]
        relation=" ".join([str(m.get("related_articles") or ""),str(m.get("summary") or ""),
            " ".join(map(str,m.get("keywords") or []))])
        article_numbers=list(dict.fromkeys(re.findall(r"điều\s+(\d+)",relation,flags=re.IGNORECASE)))
        related_ids=[]
        if base and d is not base:
            for n in base["nodes"]:
                if any(re.search(r"(?:^| > )dieu\s+"+re.escape(number)+r"(?:\s| >|$)",
                        n["path"],flags=re.IGNORECASE) for number in article_numbers):
                    related_ids.append(n["node_id"])
        is_base=d is base
        candidates.append({"file_name":d["file_name"],"metadata":{
            "so_luat":str(m.get("so_luat") or ""),"date":str(m.get("date") or ""),
            "document_type":str(m.get("document_type") or ""),
            "related_articles":str(m.get("related_articles") or ""),
            "summary":str(m.get("summary") or ""),"keywords":m.get("keywords") or []},
            "nodes":[] if is_base else [{"node_id":n["node_id"],"type":n["type"],
                "number":n["number"],"title":n["title"],"path":n["path"],
                "content":n["searchable"]} for n in d["nodes"]],
            "uses_base_law_nodes":is_base,"related_base_node_ids":related_ids})

    prompt=f'''Bạn là bộ truy xuất pháp luật lao động Việt Nam. Thực hiện toàn bộ các bước trong MỘT lần:
1. Chuẩn hóa câu hỏi tiếng Việt, chỉ sửa lỗi chính tả/lỗi gõ/diễn đạt; không trả lời, giải thích hoặc thêm ý.
2. Dùng metadata chọn tối đa 2 văn bản có khả năng trực tiếp giải quyết câu hỏi. Đánh giá summary, keywords, document_type và related_articles; không chọn chỉ vì trùng từ khóa chung.
3. Với mỗi văn bản được chọn, chọn đúng một node phù hợp nhất, ưu tiên quy định trực tiếp; không ghép node, suy diễn hoặc tạo ID. Nếu không có node thực sự phù hợp, dùng null. Node của văn bản thường phải lấy từ nodes của văn bản đó. Nếu chọn Bộ luật Lao động 2019, lấy từ base_law_nodes.
4. Với văn bản hướng dẫn, chỉ chọn related_base_node_id từ các ID được liệt kê trong related_base_node_ids khi metadata dẫn chiếu rõ điều khoản của Bộ luật Lao động 2019; nếu không chắc chắn, dùng null. Không cần chọn node liên quan cho chính Bộ luật Lao động.
Chỉ trả JSON theo mẫu: {{"normalized_query":"...","selections":[{{"file_name":"tên file có trong dữ liệu","node_id":"ID hoặc null","related_base_node_id":"ID hoặc null"}}]}}. Nếu không có văn bản phù hợp, selections là [].
Câu hỏi gốc: {query}
Danh sách văn bản, metadata và node:
{json.dumps(candidates,ensure_ascii=False)}
Các node Bộ luật Lao động 2019:
{json.dumps(base_nodes,ensure_ascii=False)}'''
    raw=llm(prompt); match=re.search(r"\{.*\}",raw,flags=re.DOTALL)
    if not match: return query.strip(),None
    try: response=json.loads(match.group(0))
    except json.JSONDecodeError: return query.strip(),None
    if not isinstance(response,dict): return query.strip(),None
    result=response.get("normalized_query")
    q=result.strip().strip('"') if isinstance(result,str) and result.strip() else query.strip()
    selections=response.get("selections")
    if not isinstance(selections,list): return q,None
    selected_by_name={}
    valid_names={d["file_name"] for d in law_documents}
    for selection in selections:
        if not isinstance(selection,dict): continue
        name=selection.get("file_name")
        if isinstance(name,str) and name in valid_names and name not in selected_by_name:
            selected_by_name[name]=selection
    selected_docs=[d for d in law_documents if d["file_name"] in selected_by_name][:2]
    for doc in selected_docs:
        selection=selected_by_name[doc["file_name"]]
        node_id=selection.get("node_id")
        if node_id is None: continue
        node=next((n for n in doc["nodes"] if str(n["node_id"])==str(node_id)),None)
        if node is None: continue
        related=[]; related_id=selection.get("related_base_node_id")
        if base and doc is not base and related_id is not None:
            md=doc["metadata"]
            relation=" ".join([str(md.get("related_articles") or ""),str(md.get("summary") or ""),
                " ".join(map(str,md.get("keywords") or []))])
            if re.search(r"điều\s+\d+",relation,flags=re.IGNORECASE):
                article_numbers=list(dict.fromkeys(re.findall(r"điều\s+(\d+)",relation,flags=re.IGNORECASE)))
                allowed_ids={str(n["node_id"]) for n in base["nodes"] if any(
                    re.search(r"(?:^| > )dieu\s+"+re.escape(number)+r"(?:\s| >|$)",
                        n["path"],flags=re.IGNORECASE) for number in article_numbers)}
                if str(related_id) in allowed_ids:
                    base_node=next((n for n in base["nodes"] if str(n["node_id"])==str(related_id)),None)
                    if base_node: related=[base_node]
        base_md={k:base["metadata"].get(k,"") for k in ("so_luat","date")} if related and base else {}
        tree={"selected_node":{k:node.get(k,"") for k in
            ("file_name","type","number","title","path","content")},
            "related_base_nodes":[{k:n.get(k,"") for k in
                ("file_name","type","number","title","path","content")} for n in related],
            "related_base_metadata":base_md,"metadata":{k:doc["metadata"].get(k,"") for k in
            ("so_luat","date","document_type","related_articles","summary")}}
        return q,tree
    return q,None

def vector_search(q,threshold=SIMILARITY_THRESHOLD,top_k=TOP_K_VECTOR):
    if len(chunks)!=embeddings.shape[0]: raise ValueError("Số chunks khác số vector.")
    tokenized=word_tokenize(q or "",format="text")
    qvec=embedding_model.encode([tokenized],convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)[0]
    matrix=np.asarray(embeddings,dtype=np.float32)
    qv=np.asarray(qvec,dtype=np.float32).reshape(1,-1)
    norms=np.linalg.norm(matrix,axis=1,keepdims=True); norms[norms==0]=1e-12
    qnorm=np.linalg.norm(qv,axis=1,keepdims=True); qnorm[qnorm==0]=1e-12
    scores=((matrix/norms)@(qv/qnorm).T).ravel()
    hits=[]
    for idx in np.argsort(scores)[::-1]:
        score=float(scores[idx])
        if score<threshold: break
        c=chunks[int(idx)]; txt=str(c.get("text") or c.get("content") or "").strip()
        if not txt: continue
        hits.append({"similarity":score,"text":txt,"siteurl":str(c.get("siteurl") or c.get("url") or ""),
            "postdate":str(c.get("postdate") or c.get("date") or "")})
        if len(hits)>=top_k: break
    return hits

def answer_from_tree_with_vector(query,tree_result,vector_hits):
    if not isinstance(tree_result,dict) or not tree_result.get("selected_node"): return FALLBACK_ANSWER
    selected=tree_result["selected_node"]; related=tree_result.get("related_base_nodes") or []
    vector_context=[{"similarity":h.get("similarity"),"text":h.get("text",""),
        "url":h.get("siteurl",""),"date":h.get("postdate","")} for h in (vector_hits or [])]
    prompt=f'''Bạn là trợ lý tra cứu pháp luật lao động Việt Nam. Trả lời tiếng Việt tự nhiên, chính xác, chỉ dựa trên dữ liệu được cung cấp.

THỨ TỰ ƯU TIÊN:
1. Node được truy xuất từ cây là căn cứ chính.
2. Node bộ luật lao động 2019 liên quan (nếu có) dùng để giải thích/bổ nghĩa cho node nghị định hoặc thông tư.
3. Vector chỉ là nguồn bổ trợ, chỉ dùng khi nhất quán với căn cứ cây. Nếu mâu thuẫn, bỏ qua phần vector mâu thuẫn. Không tạo câu trả lời pháp lý độc lập từ vector.
4. Không suy diễn hoặc bổ sung kiến thức ngoài dữ liệu.

YÊU CẦU:
Dựa vào context trên, hãy trả lời cho câu hỏi query, có dẫn chứng pháp lý rõ ràng (tránh lập luận dài dòng, trả lời câu hỏi trước, sau đó giải thích lý do).
Lý giải cho câu trả lời trên bằng văn xuôi, không dùng gạch đầu dòng/chấm phẩy. Nêu tên/số hiệu văn bản và ngày hiệu lực từ metadata (chương, điều, khoản, điểm nếu có trong path). Diễn đạt sát content. Nếu có node bộ luật gốc, dùng metadata của Bộ luật Lao động 2019 để nêu số hiệu văn bản và quan hệ giữa điều khoản gốc với quy định hướng dẫn. Không bịa ngày ban hành/hiệu lực hoặc lấy các thông tin này từ node. Không nhắc quy trình nội bộ. (tóm tắt nội dung lại nhiều nhất có thể nhưng vẫn đầy đủ thông tin pháp lý cần thiết)

Câu hỏi: {query}
Node pháp luật chính: {json.dumps(selected,ensure_ascii=False)}
Node bộ luật lao động 2019 liên quan: {json.dumps(related,ensure_ascii=False)}
Metadata văn bản chính: {json.dumps(tree_result.get("metadata",{}),ensure_ascii=False)}
Metadata Bộ luật Lao động 2019: {json.dumps(tree_result.get("related_base_metadata",{}),ensure_ascii=False)}
Vector bổ trợ: {json.dumps(vector_context,ensure_ascii=False)}'''
    ans=llm(prompt,0.3)
    return ans if ans else FALLBACK_ANSWER

@app.get("/api/health")
def health():
    return {"ok":INIT_ERROR is None,"error":INIT_ERROR}

@app.post("/api/chat")
def chat(req:ChatRequest):
    if INIT_ERROR: raise HTTPException(status_code=503,detail=INIT_ERROR)
    query=req.message.strip()
    if not query: raise HTTPException(status_code=400,detail="Vui lòng nhập câu hỏi.")
    try:
        normalized,tree=retrieve_legal_context(query)
        vectors=vector_search(normalized)
        answer=answer_from_tree_with_vector(normalized,tree,vectors)
        sources=[]
        if tree and tree.get("selected_node"):
            sources.append({"document":tree.get("metadata",{}).get("so_luat",""),
                "effective_date":tree.get("metadata",{}).get("date",""),
                "path":tree.get("selected_node",{}).get("path","")})
        return {"answer":answer,"normalized_query":normalized,"sources":sources}
    except Exception as e:
        raise HTTPException(status_code=500,detail=f"Lỗi xử lý câu hỏi: {e}")
