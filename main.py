
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from core.config import DATA_DIR

from api.search import router


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("DRES V2 starting...")

    yield

    print("DRES V2 shutting down...")


app = FastAPI(
    title="DRES Image Retrieval V2",
    description=(
        "Qwen3-VL Embedding + FAISS + RRF "
        "+ Qwen3-VL Reranker"
    ),
    version="2.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


app.mount(
    "/images",
    StaticFiles(directory=str(DATA_DIR)),
    name="images"
)


app.include_router(router)


@app.get("/")
def root():

    return {
        "name": "DRES Retrieval V2",
        "docs": "/docs",
        "status": "running"
    }


@app.get("/test", response_class=HTMLResponse)
def test_page():

    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>DRES Image Retrieval Test</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 30px;
    background: #101114;
    color: #f5f5f5;
    font-family: Arial, sans-serif;
}

.container {
    max-width: 1400px;
    margin: auto;
}

h1 {
    font-size: 28px;
    margin-bottom: 8px;
}

.subtitle {
    color: #999;
    margin-bottom: 28px;
}

.search-box {
    display: flex;
    gap: 12px;
    margin-bottom: 15px;
}

input {
    flex: 1;
    min-width: 0;
    padding: 15px;
    border-radius: 8px;
    border: 1px solid #34363d;
    background: #1c1e23;
    color: white;
    font-size: 15px;
}

select, button {
    padding: 14px 18px;
    border-radius: 8px;
    border: none;
    font-size: 14px;
}

select {
    background: #25272d;
    color: white;
}

button {
    background: #3478f6;
    color: white;
    cursor: pointer;
}

button:disabled {
    opacity: 0.5;
    cursor: wait;
}

.status {
    color: #aaa;
    margin: 18px 0;
}

.results {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 18px;
}

.card {
    background: #1b1d22;
    border: 1px solid #30323a;
    border-radius: 10px;
    overflow: hidden;
}

.card img {
    width: 100%;
    aspect-ratio: 4 / 3;
    object-fit: contain;
    background: #090909;
}

.info {
    padding: 12px;
    font-size: 13px;
    line-height: 1.7;
    color: #bbb;
    overflow-wrap: anywhere;
}

.rank {
    color: #fff;
    font-weight: bold;
    font-size: 15px;
}

.score {
    color: #67a0ff;
}

@media(max-width: 900px) {
    .results {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media(max-width: 550px) {
    body {
        padding: 15px;
    }

    .search-box {
        flex-wrap: wrap;
    }

    .results {
        grid-template-columns: 1fr;
    }
}

</style>
</head>

<body>

<div class="container">

    <h1>DRES Image Retrieval</h1>

    <div class="subtitle">
        Qwen3-VL-Embedding + FAISS Image Search
    </div>

    <div class="search-box">

        <input
            id="query"
            type="text"
            placeholder="Describe the image in English..."
        >

        <select id="topK">
            <option value="10">Top 10</option>
            <option value="20">Top 20</option>
            <option value="50">Top 50</option>
            <option value="100">Top 100</option>
        </select>
        
        <select id="captureHour">
            <option value="">All hours</option>
            <option value="8">08:00</option>
            <option value="9">09:00</option>
            <option value="10">10:00</option>
            <option value="11">11:00</option>
            <option value="12">12:00</option>
            <option value="13">13:00</option>
            <option value="14">14:00</option>
            <option value="15">15:00</option>
            <option value="16">16:00</option>
            <option value="17">17:00</option>
            <option value="18">18:00</option>
            <option value="19">19:00</option>
            <option value="20">20:00</option>
        </select>
        
        <div class="form-group">
            <label for="searchMode">Search Mode</label>
            <select id="searchMode">
                <option value="image">Image-only</option>
                <option value="hybrid">Hybrid</option>
            </select>
        </div>
        
        <div class="form-group">
            <label for="useReranker">Reranker</label>
            <select id="useReranker">
                <option value="false">Disabled</option>
                <option value="true">Enabled</option>
            </select>
        </div>
        
        <button id="searchBtn" onclick="searchImages()">
            Search
        </button>

    </div>

    <div id="status" class="status">
        Enter a query to search images.
    </div>

    <div id="results" class="results"></div>

</div>

<script>

const queryInput = document.getElementById("query");

queryInput.addEventListener("keydown", event => {
    if (event.key === "Enter") {
        searchImages();
    }
});

async function searchImages() {

    const query = queryInput.value.trim();

    if (!query) {
        alert("Please enter a query.");
        return;
    }

    const topK = Number(
        document.getElementById("topK").value
    );
    const hourValue = document.getElementById("captureHour").value;
    const button = document.getElementById("searchBtn");
    const status = document.getElementById("status");
    const results = document.getElementById("results");

    button.disabled = true;
    status.textContent = "Searching images...";
    results.replaceChildren();

    try {

        const mode = document.getElementById("searchMode").value;
        const useReranker = document.getElementById("useReranker").value === "true";
        
        const response = await fetch("/api/search", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                query: query,
                mode: mode,
                top_k: topK,
                candidate_k: 100,
                capture_hour: hourValue === "" ? null : Number(hourValue),
                use_reranker: useReranker
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Search failed"
            );
        }

        status.textContent =
            `Found ${data.count} results | ` +
            `Candidates: ${data.candidate_count} | ` +
            `Reranker: ${data.reranked}`;

        data.results.forEach((item, index) => {

            const card = document.createElement("div");
            card.className = "card";

            const img = document.createElement("img");
            img.src = item.image_url;
            img.alt = item.filename;
            img.loading = "lazy";

            const info = document.createElement("div");
            info.className = "info";

            const rank = document.createElement("div");
            rank.className = "rank";
            rank.textContent = `#${index + 1} ${item.filename}`;

            const batch = document.createElement("div");
            batch.textContent = `Batch: ${item.batch_id}`;

            const hour = document.createElement("div");
            hour.textContent = `Hour: ${item.capture_hour}`;

            const similarity = document.createElement("div");
            similarity.className = "score";
            similarity.textContent =
                `Image similarity: ${
                    Number(item.image_similarity || 0).toFixed(4)
                }`;

            info.append(
                rank,
                batch,
                hour,
                similarity
            );

            card.append(img, info);

            results.appendChild(card);

        });

    } catch (error) {

        status.textContent = "Error: " + error.message;

    } finally {

        button.disabled = false;

    }
}

</script>

</body>
</html>
"""
