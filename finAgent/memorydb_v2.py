import os
import faiss
import pickle
import logging
import shutil
import numpy as np
from datetime import date, datetime
from itertools import repeat
from sortedcontainers import SortedList
# from embedding import OpenAILongerThanContextEmb
from typing import List, Union, Dict, Any, Tuple, Callable
import hashlib
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_core.documents import Document
from pydantic import BaseModel
from .shared import recency_score, importance_score, merge_score

from config.consts import USE_RECENCY_SCORE

# from .memory_functions import (
#     ImportanceScoreInitialization,
#     get_importance_score_initialization_func,
#     R_ConstantInitialization,
#     LinearCompoundScore,
#     ExponentialDecay,
#     LinearImportanceScoreChange,
# )

from pathlib import Path
import yaml
# rt_pth = Path(os.path.abspath(__file__)).parent.parent
# with (rt_pth/"config/data_log.yaml").open("rb") as fp:
#     log_cfg = yaml.safe_load(fp)

# model_output_log = rt_pth/log_cfg["log_path"]

module_root_pth = Path(os.path.abspath(__file__)).parent.parent
with (module_root_pth/"config/data_log.yaml").open("rb") as fp:
    log_cfg = yaml.safe_load(fp)
rt_pth = Path(log_cfg["finagent_result_root"])

model_output_log = rt_pth/log_cfg["log_path"]

class MemoryMesssage(BaseModel):
    symbol: str
    memory_type: str
    dt: datetime
    text: str
    access_count: int = 0
    # id: int = None 

class MemoryMesssageQuery(BaseModel):
    symbol: str
    memory_type: str
    text: str


class MemoryDB:
    def __init__(
        self,
        db_name: str,
        emb_config: Dict[str, Any],
        # topk: int = 3,
        logger: logging.Logger = None,
    ) -> None:
        # db attributes
        self.db_name = db_name
        self.emb_config = emb_config
        #initialize memory
        # self.topk = topk ##
        self.logger = logger
        
        #setup embedding model
        self.emb_model, self.emb_dim = self.setup_emb_model(self.emb_config)
        #
        self.index_mem = faiss.IndexFlatL2(self.emb_dim)
        self.universe = FAISS(
            embedding_function = self.emb_model,
            index = self.index_mem,
            docstore = InMemoryDocstore(),
            index_to_docstore_id = {},
            normalize_L2 = False,
            distance_strategy = DistanceStrategy.EUCLIDEAN_DISTANCE #EUCLIDEAN_DISTANCE #"COSINE"
        )

    def setup_emb_model(self, emb_config):
        if emb_config["embedding_model"].startswith("llama") or emb_config["embedding_model"].startswith("hugging-quants/Meta-Llama-3.1"):
            # from langchain_community.embeddings import OllamaEmbeddings
            from .ollama_embed import OllamaEmbeddings
            param = {
                "model": emb_config["embedding_model"],
                "show_progress": False,
            }
            if emb_config["base_url"]:
                param["base_url"] = emb_config["base_url"]
            emb_model = OllamaEmbeddings(
                **param
                # model = embedding_model,
                # show_progress = verbose
            )
            vec = emb_model.embed_query("hello")
            emb_dim = len(vec)
        else:
            from langchain_openai import OpenAIEmbeddings
            openai_api_key = os.environ.get("OPENAI_API_KEY")
            emb_model = OpenAIEmbeddings(
                model = emb_config["embedding_model"],
                api_key = openai_api_key,
                chunk_size = 5000,
                show_progress_bar = False,
            )
            vec = emb_model.embed_query("hello")
            emb_dim = len(vec)
        return emb_model, emb_dim
    
    def doc_id(self, text):
        docid = int(hashlib.sha256(text.encode('utf-8')).hexdigest(), 16) % 10**8
        return docid
    
    def update_access_count(self, ids: List[int]):
        def get_doc(doc_id):
            doc = self.universe.docstore.search(doc_id)
            if doc:
                try:
                    doc.metadata["access_count"] += 1
                except:
                    if self.logger:
                        self.logger.info(f"*** Warning: error in update_access_count: {doc_id}, {doc}")
                    else:
                        print(f"*** Warning: error in update_access_count: {doc_id}, {doc}")
                # self.universe.docstore.update(doc_id, doc)
        for x in ids:
            get_doc(x)

    def fetch_memory_by_ids(self, ids):
        docs = map(lambda x: self.universe.docstore.search(x), ids)
        return docs

    def add_memory(self, mem_mesg: List[MemoryMesssage]):
        """
        Memory meta: symbol, memory_type, datetime, text, + access_count 
        """
        docs = []
        ids = []
        for v in mem_mesg:
            text = v.text
            meta = dict(v)
            del meta["text"]
            id = self.doc_id(v.dt.isoformat() + "\n" + text)
            meta["id"] = id  
            content = Document(page_content = text, metadata = meta)
            docs.append(content)  
            ids.append(id)        
        self.universe.add_documents(documents = docs, ids = ids)

        return ids

    def del_memory(self, mem_id: List[int]):
        self.universe.delete(ids = mem_id)

    def query(self, q_mesg: MemoryMesssage, topk = 3, fetch_k = 20):
        meta = {
            "symbol": q_mesg.symbol,
            "memory_type": q_mesg.memory_type,
        }

        results = self.universe.similarity_search_with_score(query = q_mesg.text, k = topk, filter = meta, fetch_k = fetch_k)
        # for doc, score in results:
        #     print(f"* [SIM={score:3f}] {doc.page_content} [{doc.metadata}]")        

        return results
    
    def update_access_count_with_feed_back(  # test pass
        self, symbol: str, ids: List[int], feedback: List[int]
    ) -> List[int]:
        if symbol not in self.universe:
            return []
        
    def step(self) -> List[int]:
        return None

    def save_checkpoint(self, name: str, path: str, force: bool = False) -> None:
        if os.path.exists(os.path.join(path, name)):
            if not force:
                raise FileExistsError(f"Memory db {name} already exists")
            shutil.rmtree(os.path.join(path, name))
        os.mkdir(os.path.join(path, name))
        # save config dict
        state_dict = {
            "db_name": self.db_name,
            "emb_config": self.emb_config,
            "logger": self.logger,
            "index_mem": self.index_mem,
            # "topk": self.topk
        }
        with open(os.path.join(path, name, "state_dict.pkl"), "wb") as f:
            pickle.dump(state_dict, f)
        # save universe
        universe_index_file = os.path.join(path, name, "universe_index.pkl")
        self.universe.save_local(universe_index_file)

    @classmethod
    def load_checkpoint(cls, path: str) -> "MemoryDB":
        # load state dict
        with open(os.path.join(path, "state_dict.pkl"), "rb") as f:
            state_dict = pickle.load(f)

        # create object
        obj = cls(
            db_name = state_dict["db_name"],
            emb_config = state_dict["emb_config"],
            logger = state_dict["logger"],
            # topk = state_dict["topk"]
            # universe = universe,
        )

        universe_index_file = os.path.join(path, "universe_index.pkl")
        obj.universe = obj.universe.load_local(
            universe_index_file, 
            embeddings = obj.emb_model, 
            allow_dangerous_deserialization = True,
            normalize_L2 = False,
            distance_strategy = DistanceStrategy.EUCLIDEAN_DISTANCE, #EUCLIDEAN_DISTANCE #"COSINE"
        )
        
        return obj


class BrainDB:
    def __init__(
        self,
        agent_name: str,
        emb_config: Dict[str, Any],
        knge_memory: Dict[str, MemoryDB], #memory key-value, key=memory type
        knge_memory_docids: Dict[str, Dict],
        logger: logging.Logger,
    ):
        self.agent_name = agent_name
        self.emb_config = emb_config
        self.knge_memory = knge_memory
        self.removed_ids = []
        self.logger = logger
        self.knge_memory_docids = knge_memory_docids

    # def set_logger(self, logger_file):
    #     self.logger = logger_file

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "BrainDB":
        # other states
        agent_name = config["general"]["agent_name"]

        # logger
        # logger = logging.getLogger(__name__)
        # logger.setLevel(logging.INFO)
        # logging_formatter = logging.Formatter(
        #     "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        #     datefmt="%Y-%m-%d %H:%M:%S",
        # )
        # file_handler = logging.FileHandler(
        #     os.path.join(
        #         model_output_log,
        #         f'{config["general"]["trading_symbol"]}_run.log',
        #     ),
        #     mode="a",
        # )
        # file_handler.setFormatter(logging_formatter)
        # logger.addHandler(file_handler)

        emb_config = config["agent"]["agent_1"]["embedding"]["detail"]

        # memory layers
        knge_memory = {}
        knge_memory_docids = {}
        for mem_name in config["memory"]["mem_set"]: #["technical_analysis","short_mem","mid_mem","long_mem"]:
            knge_memory[mem_name] = MemoryDB(
                db_name = f"{agent_name}",
                emb_config = emb_config,
                # topk = config["top_k"],
                logger = config.get('logger_file', None),
            )
            knge_memory_docids[mem_name] = {}

        return cls(
            emb_config = emb_config,
            agent_name = agent_name,
            knge_memory = knge_memory,
            knge_memory_docids = knge_memory_docids,
            logger = config.get('logger_file', None),
        )

    def fetch_memory_by_ids(self, memory_type: str, docid: list[int]):
        docs = self.knge_memory[memory_type].fetch_memory_by_ids(docid)
        return docs

    def add_memory(
        self, symbol: str, 
        date: date, 
        text: Union[List[str], str], 
        memory_type: str, #technical_analysis, short, mid, long, reflection
    ) -> list[int]:
        mem_clip = []
        docs = text if isinstance(text, list) else [text]
        for dt, doc in zip([date] * len(docs), docs):
            mem_ele = MemoryMesssage(
                symbol = symbol,
                memory_type = memory_type,
                dt = dt,
                text  = doc,
                access_count = 0,
            )
            mem_clip.append(mem_ele)
        docsid = self.knge_memory[memory_type].add_memory(mem_clip)

        #update memory document db
        self.knge_memory_docids[memory_type][dt] = docsid

        return docsid

    def prepare_docid(
        self, symbol: str, 
        date: date, 
        text: Union[List[str], str], 
        memory_type: str, #technical_analysis, short, mid, long, reflection
    ):
        """
        prepare document ids
        """
        ids = []
        docs = text if isinstance(text, list) else [text]
        for dt, text in zip([date] * len(docs), docs):
            id = self.knge_memory[memory_type].doc_id(dt.isoformat() + "\n" + text)
            ids.append(id)        

        return list(zip(ids, docs))
    
    def query(self, 
        symbol: str, 
        query_text: str, 
        top_k: int,
        memory_type: str,
        fetch_k: int,
        cur_date: datetime,
    ) -> Tuple[List[str], List[int]]:
        query_text = query_text if isinstance(query_text, list) else [query_text]
        results = []
        for text in query_text:
            mem_ele = MemoryMesssageQuery(
                symbol = symbol,
                memory_type = memory_type,
                text  = text,
            )
            # result = self.knge_memory[memory_type].query(mem_ele, top_k, fetch_k)
            result = self.knge_memory[memory_type].query(mem_ele, fetch_k, fetch_k)
            results.extend(result)
        # results = sorted(results, key = lambda x: x[1])
        out_content = {}
        for d in results:
            d1 = d[0].metadata
            score = 1.0 - 0.5 * d[1] #[TODO] MUST EU distance, 
            age = (cur_date - d1["dt"]).days
            recy_score = recency_score(age, memory_type)
            imp_score = importance_score(age, memory_type)

            # if sim_score < 0.7:
            #     break

            if USE_RECENCY_SCORE:
                score = merge_score(score, recy_score, imp_score)

            # d1["text"] = d[0].page_content

            if d[0].page_content in out_content:
                if d1["dt"] < out_content[d[0].page_content]["dt"]:
                # if score > out_content[d[0].page_content]["score"]:
                    out_content[d[0].page_content] = {"dt": d1["dt"], "id": d1["id"], "score": score}
            else:
                out_content[d[0].page_content] = {"dt": d1["dt"], "id": d1["id"], "score": score}
            # if len(out_content) >= top_k:
            #     break
            # out_content.append((d[0].page_content, d1["id"], d1["dt"], score))
            # out_ids.append(d[0].metadata["id"])

        # out_content = sorted(out_content, key = lambda x: x[-1], reverse=True)
        out_content = sorted(out_content.items(), key = lambda x: x[1]["score"], reverse = True)

        out_content_text = []
        out_ids = []

        for ky, kv in out_content:
            out_content_text.append(ky)
            out_ids.append(kv["id"])
            if len(out_ids) >= top_k:
                break
        return out_content_text, out_ids


    def update_access_count_with_feed_back(
        self, 
        symbol: str, 
        ids: Union[List[int], int], 
        feedback: int,
        memory_type: str,
    ) -> None:
        if isinstance(ids, int):
            ids = [ids]
        self.knge_memory[memory_type].update_access_count(ids)

        # ids = [i for i in ids if i not in self.removed_ids]
        # feedback_list = list(repeat(feedback, len(ids)))  # match length
        # success_ids = []
        

    def step(self, cur_date) -> None:
        #[TODO] lifecycle cycle, relevane score, time decay, important score
        pass

        # def filter_mem(cdt, dt):
        #     age = (cdt - dt).days
        #     recy_score = recency_score(age, mem_type)
        #     imp_score = importance_score(age, mem_type)
        #     if recy_score <= 0.05 or imp_score <= (5.0 / 80):
        #         return True
        #     else:
        #         return False
        # for mem_type, memdocs in self.knge_memory_docids.items():
        #     rmids = []
        #     rmids_dt = []
        #     for vv in filter(lambda x: filter_mem(cur_date, x[0]), memdocs.items()):
        #         rmids.extend(vv[1])
        #         rmids_dt.append(vv[0])
        #     if len(rmids):
        #         self.knge_memory[mem_type].del_memory(rmids)
        #         for x in rmids_dt:
        #             del self.knge_memory_docids[mem_type][x]
        #         if self.logger:
        #             self.logger.info(f"** Memory release -> {mem_type}, {list(zip(rmids_dt, rmids))}")
        #         else:
        #             print(f"** Memory release -> {mem_type}, {list(zip(rmids_dt, rmids))}")

    def save_checkpoint(self, path: str, force: bool = False) -> None:
        if os.path.exists(path):
            if not force:
                raise FileExistsError(f"Brain db {path} already exists")
            shutil.rmtree(path)
        os.mkdir(path)

        # save state dict
        state_dict = {
            "agent_name": self.agent_name,
            "emb_config": self.emb_config,
            "removed_ids": self.removed_ids,
            "logger": self.logger,
            "mem_type_set": list(self.knge_memory.keys()),
            "knge_memory_docids": self.knge_memory_docids,
        }
        with open(os.path.join(path, "state_dict.pkl"), "wb") as f:
            pickle.dump(state_dict, f)

        # save memory layer
        for mem_name, mem_val in self.knge_memory.items():
            self.knge_memory[mem_name].save_checkpoint(name=mem_name, path = path, force = force)

    @classmethod
    def load_checkpoint(cls, path: str):
        # load state dict
        with open(os.path.join(path, "state_dict.pkl"), "rb") as f:
            state_dict = pickle.load(f)

        # load memory
        knge_memory = {}
        for mem_name in state_dict["mem_type_set"]:
            knge_memory[mem_name] = MemoryDB.load_checkpoint(
                os.path.join(path, mem_name) #"knge_memory")
            )
        knge_memory_docids = state_dict["knge_memory_docids"]

        obj = cls(
            agent_name = state_dict["agent_name"],
            emb_config = state_dict["emb_config"],
            knge_memory = knge_memory,
            knge_memory_docids = knge_memory_docids,
            logger = state_dict["logger"],
        )

        obj.removed_ids = state_dict["removed_ids"].copy()

        return obj


# if __name__ == "__main__":
#     emb_config = {
#         "base_url": "http://localhost:11434",
#         "embedding_model": "llama3.1:8b-instruct-q5_K_M"
#     }
#     symbol = "QQQ"
#     data = prepare_env_data(symbol=symbol, from_dt = "2024-01-01", to_dt="2024-01-10", source = 'yfinance', use_news=False, use_sec=False, use_finnhub_news_mi=False)

#     inst_memdb = MemoryDB(db_name = "memory", emb_config=emb_config, logger=None)
#     brain = BrainDB(agent_name = "memory", emb_config=emb_config, knge_memory=inst_memdb, logger=None)
#     count = 0
#     for dt, kv in data.items():
#         docs = kv["technical_analysis"][symbol]
#         brain.add_memory(symbol, dt.isoformat(), docs, "technical_analysis")
#         count += 1
#         if count >= 5:
#             break
#     brain.save_checkpoint("/home/gs/work/FinAgent_result/memdb_test", force=True)
#     # count = 0
#     # for dt, kv in data.items():
#     #     docs = kv["technical_analysis"][symbol]
#     #     mem_clip = []
#     #     for text in docs:
#     #         mem_ele = MemoryMesssage(
#     #             symbol = symbol,
#     #             memory_type = "technical_analysis",
#     #             dt = dt.isoformat(),
#     #             text  = text
#     #             # access_count: int = 0 
#     #         )
#     #         mem_clip.append(mem_ele)
#     #     inst_memdb.add_memory(mem_clip)
#     #     count += 1
#     #     if count >= 5:
#     #         break
#     # inst_memdb = MemoryDB.load_checkpoint("/home/gs/work/FinAgent_result/memdb_test")
#     # for dt, kv in data.items():
#     #     text = kv["technical_analysis"][symbol][0]
#     #     docid = inst_memdb.doc_id(text)
#     #     mem_ele = MemoryMesssageQuery(
#     #             symbol = symbol,
#     #             memory_type = "technical_analysis",
#     #             text  = text
#     #         )
#     #     result = inst_memdb.query(mem_ele)

#     #     #
#     #     inst_memdb.update_access_count([docid])
#     #     break

#     # #save
#     # inst_memdb.save_checkpoint("memdb_test", "/home/gs/work/FinAgent_result", force = True)


#     # inst_memdb2 = MemoryDB.load_checkpoint("/home/gs/work/FinAgent_result/memdb_test")
#     # inst_memdb2 = MemoryDB(db_name = "memory", emb_config=emb_config, logger=None)
#     brain = BrainDB.load_checkpoint("/home/gs/work/FinAgent_result/memdb_test")

#     for dt, kv in data.items():
#         text = kv["technical_analysis"][symbol][0]
#         docid = inst_memdb2.doc_id(text)
#         mem_ele = MemoryMesssageQuery(
#                 symbol = symbol,
#                 memory_type = "technical_analysis",
#                 text  = text
#             )
#         result = inst_memdb2.query(mem_ele)
#         break

#         #
#         inst_memdb2.update_access_count([docid])
#     #     break

#     print("adad")

