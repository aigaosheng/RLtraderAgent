import os
import numpy as np
from typing import List, Union
from langchain_community.embeddings import OpenAIEmbeddings
# from langchain_community.embeddings import OllamaEmbeddings

class OpenAILongerThanContextEmb:
    """
    Embedding function with openai as embedding backend.
    If the input is larger than the context size, the input is split into chunks of size `chunk_size` and embedded separately.
    The final embedding is the average of the embeddings of the chunks.
    Details see: https://github.com/openai/openai-cookbook/blob/main/examples/Embedding_long_inputs.ipynb
    """

    def __init__(
        self,
        base_url: str = None,
        openai_api_key: Union[str, None] = None,
        embedding_model: str = "llama3.1", #"text-embedding-ada-002",
        chunk_size: int = 5000,
        verbose: bool = False,
    ) -> None:
        """
        Initializes the Embedding object.

        Args:
            openai_api_key (str): The API key for OpenAI.
            embedding_model (str, optional): The model to use for embedding. Defaults to "text-embedding-ada-002".
            chunk_size (int, optional): The maximum number of token to send to openai embedding model at one time. Defaults to 5000.
            verbose (bool, optional): Whether to show progress bar during embedding. Defaults to False.

        Returns:
            None
        """

        if embedding_model.startswith("llama") or embedding_model.startswith("hugging-quants/Meta-Llama-3.1"):
            from langchain_community.embeddings import OllamaEmbeddings
            param = {
                "model": embedding_model,
                "show_progress": verbose,
            }
            if base_url:
                param["base_url"] = base_url
            self.emb_model = OllamaEmbeddings(
                **param
                # model = embedding_model,
                # show_progress = verbose
            )
        else:
            self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            self.emb_model = OpenAIEmbeddings(
                model = embedding_model,
                api_key = self.openai_api_key,
                chunk_size = chunk_size,
                show_progress_bar = verbose,
            )

    def _emb(self, text: Union[List[str], str]) -> List[List[float]]:
        """
        Asynchronously performs embedding on a list of text.

        This method calls the `aembed_documents` method of the `emb_model` object to embed the input text.

        Args:
            self: The instance of the class.
            text (List[str]): A list of text to be embedded.

        Returns:
            List[List[float]]: The embeddings of the input text as a list of lists of floats.

        """
        if isinstance(text, str):
            text = [text]
        try:
            return self.emb_model.embed_documents(texts=text, chunk_size=None)
        except:
            return self.emb_model.embed_documents(texts=text)

    def __call__(self, text: Union[List[str], str], is_norm = True) -> np.ndarray:
        """
        Performs embedding on a list of text.

        This method calls the `_emb` method to asynchronously embed the input text using the `emb_model` object.

        Args:
            self: The instance of the class.
            text (List[str]): A list of text to be embedded.

        Returns:
            np.array: The embedding of the input text as a NumPy array.

        """
        vecs = np.array(self._emb(text)).astype("float32")
        if is_norm:
            for k in range(vecs.shape[0]): 
                vecs[k] = vecs[k] / np.linalg.norm(vecs[k])
        return vecs

    def get_embedding_dimension(self):
        """
        Returns the dimension of the embedding.

        This method checks the value of `self.emb_model.model` and returns the corresponding embedding dimension. If the model is not implemented, a `NotImplementedError` is raised.

        Args:
            self: The instance of the class.

        Returns:
            int: The dimension of the embedding.

        Raises:
            NotImplementedError: Raised when the embedding dimension for the specified model is not implemented.

        """
        if self.emb_model.model == "text-embedding-ada-002":
            return 1536
        elif  self.emb_model.model.startswith("llama3.1:8b"):
            return 4096
        elif self.emb_model.model.startswith("hugging-quants/Meta-Llama-3.1"):
            return 8192
        elif self.emb_model.model.startswith("llama3.1:70b"):
            return 8192
        else:                
            raise NotImplementedError(f"Embedding dimension for model {self.emb_model.model} not implemented")
