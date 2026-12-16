"""运行托管知识库服务，独立于 ragbase serve。"""
import logging
import os
import tempfile

import uvicorn

from ragbase.config import InternalSettings, block_local_ml_imports


def main():
    block_local_ml_imports()

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("ragbase.internal").setLevel(logging.INFO)
    settings = InternalSettings()
    # 公共解析模块导入时会读取 RAG_HOME/.env，托管进程只接受显式注入。
    with tempfile.TemporaryDirectory() as scratch:
        previous = os.environ.get("RAG_HOME")
        os.environ["RAG_HOME"] = scratch
        from ragbase.internal.api import create_app

        if previous is None:
            os.environ.pop("RAG_HOME")
        else:
            os.environ["RAG_HOME"] = previous
        app = create_app(settings)
        os.environ["RAG_HOME"] = scratch
        uvicorn.run(app, host=settings.host, port=settings.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
