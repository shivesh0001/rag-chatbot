const apiKeyInput = document.getElementById("apiKey");
const saveKeyButton = document.getElementById("saveKeyButton");
const removeKeyButton = document.getElementById("removeKeyButton");
const keyStatus = document.getElementById("keyStatus");
const pdfInput = document.getElementById("pdfInput");
const uploadButton = document.getElementById("uploadButton");
const uploadStatus = document.getElementById("uploadStatus");
const documentList = document.getElementById("documentList");
const documentCount = document.getElementById("documentCount");
const documentStatus = document.getElementById("documentStatus");
const newChatButton = document.getElementById("newChatButton");
const chatList = document.getElementById("chatList");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const chatMessages = document.getElementById("chatMessages");
const chatStatus = document.getElementById("chatStatus");
const sendButton = document.getElementById("sendButton");

let documents = [];
let chats = [];
let activeChatId = null;
let hasApiKey = false;
let requestInProgress = false;

saveKeyButton.addEventListener("click", saveApiKey);
removeKeyButton.addEventListener("click", removeApiKey);

window.addEventListener("beforeunload", event => {
    if (!requestInProgress) return;

    event.preventDefault();
    event.returnValue = "";
});

function showStatus(element, message, isError = false) {
    element.textContent = message;
    element.classList.toggle("error", isError);
}

async function readResponse(response) {
    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        throw new Error(data.error || `Request failed (${response.status})`);
    }

    return data;
}

function renderEmptyChat() {
    chatMessages.innerHTML = `<div class="empty-chat">Upload a PDF and ask a question.</div>`;
}

function renderSources(sources) {
    if (!sources.length) return "";

    return "Sources: " + sources.map(source => {
        return `${source.filename}, page ${source.page_number}`;
    }).join(" · ");
}

function escapeHtml(text) {
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

function renderMarkdown(text) {
    let html = escapeHtml(text);

    html = html.replace(/^### (.*)$/gm, "<h3>$1</h3>");
    html = html.replace(/^## (.*)$/gm, "<h2>$1</h2>");
    html = html.replace(/^# (.*)$/gm, "<h1>$1</h1>");
    html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*(.*?)\*/g, "<em>$1</em>");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/^- (.*)$/gm, "<li>$1</li>");
    html = html.replace(/(<li>.*<\/li>\n?)+/g, match => `<ul>${match}</ul>`);
    html = html.replace(/\n/g, "<br>");

    return html;
}

function addMessage(role, content, sources = []) {
    const empty = chatMessages.querySelector(".empty-chat");

    if (empty) {
        empty.remove();
    }

    const message = document.createElement("div");
    message.className = `message ${role}`;

    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = role === "user" ? "YOU" : "ASSISTANT";

    const body = document.createElement("div");
    body.className = "message-content";

    if (role === "assistant") {
        body.innerHTML = renderMarkdown(content);
    } else {
        body.textContent = content;
    }

    message.append(label, body);

    const sourceText = renderSources(sources);
    if (sourceText) {
        const sourceElement = document.createElement("div");
        sourceElement.className = "sources";
        sourceElement.textContent = sourceText;
        message.appendChild(sourceElement);
    }

    chatMessages.appendChild(message);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    return message;
}

async function loadDocuments() {
    try {
        const response = await fetch("/api/documents");
        documents = await readResponse(response);

        documentList.innerHTML = "";
        documentCount.textContent = documents.length;

        if (documents.length === 0) {
            documentList.textContent = "No PDFs uploaded yet.";
            documentList.className = "list muted";
            return;
        }

        documentList.className = "list";

        documents.forEach(doc => {
            const item = document.createElement("div");
            item.className = "document-item";

            const info = document.createElement("div");
            info.className = "document-info";

            const name = document.createElement("strong");
            name.textContent = doc.filename;

            const pages = document.createElement("small");
            pages.textContent = `${doc.page_count} pages`;

            const deleteButton = document.createElement("button");
            deleteButton.className = "delete-button";
            deleteButton.textContent = "Delete";
            deleteButton.addEventListener("click", () => deleteDocument(doc.id));

            info.append(name, pages);
            item.append(info, deleteButton);
            documentList.appendChild(item);
        });

    } catch (error) {
        showStatus(documentStatus, error.message, true);
    }
}

async function loadApiKeyStatus() {
    try {
        const response = await fetch("/api/key");
        const data = await readResponse(response);
        hasApiKey = data.has_key;
        renderApiKeyStatus();

    } catch (error) {
        showStatus(keyStatus, error.message, true);
    }
}

function renderApiKeyStatus() {
    apiKeyInput.placeholder = hasApiKey ? "Enter new key to change" : "API key";
    removeKeyButton.disabled = !hasApiKey;
    showStatus(keyStatus, hasApiKey ? "API key saved." : "No API key saved.");
}

async function saveApiKey() {
    const apiKey = apiKeyInput.value.trim();

    if (!apiKey) {
        showStatus(keyStatus, "Enter an API key first.", true);
        return;
    }

    try {
        saveKeyButton.disabled = true;

        const response = await fetch("/api/key", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ api_key: apiKey })
        });

        await readResponse(response);
        hasApiKey = true;
        apiKeyInput.value = "";
        renderApiKeyStatus();

    } catch (error) {
        showStatus(keyStatus, error.message, true);
    } finally {
        saveKeyButton.disabled = false;
    }
}

async function removeApiKey() {
    if (!hasApiKey || !confirm("Remove saved API key?")) return;

    try {
        removeKeyButton.disabled = true;

        const response = await fetch("/api/key", { method: "DELETE" });
        await readResponse(response);

        hasApiKey = false;
        apiKeyInput.value = "";
        renderApiKeyStatus();

    } catch (error) {
        showStatus(keyStatus, error.message, true);
    } finally {
        removeKeyButton.disabled = !hasApiKey;
    }
}

function renderChatList() {
    chatList.innerHTML = "";

    if (chats.length === 0) {
        chatList.textContent = "No chats yet.";
        chatList.className = "list muted";
        return;
    }

    chatList.className = "list";

    chats.forEach(chat => {
        const item = document.createElement("div");
        item.className = "chat-list-item";
        item.classList.toggle("active", chat.id === activeChatId);

        const title = document.createElement("button");
        title.className = "chat-title-button";
        title.textContent = chat.title;
        title.addEventListener("click", () => selectChat(chat.id));

        const deleteButton = document.createElement("button");
        deleteButton.className = "delete-button";
        deleteButton.textContent = "Delete";
        deleteButton.addEventListener("click", () => deleteChat(chat.id));

        item.append(title, deleteButton);
        chatList.appendChild(item);
    });
}

async function loadChats() {
    try {
        const response = await fetch("/api/chats");
        chats = await readResponse(response);
        renderChatList();

        if (!activeChatId && chats.length > 0) {
            await selectChat(chats[0].id);
        }

        if (chats.length === 0) {
            renderEmptyChat();
        }

    } catch (error) {
        chatList.textContent = error.message;
        chatList.className = "list muted";
    }
}

async function createChat() {
    try {
        const response = await fetch("/api/chats", { method: "POST" });
        const chat = await readResponse(response);
        activeChatId = chat.id;
        renderEmptyChat();
        try {
            await loadChats();
        } catch (error) {
            console.error(error);
        }

    } catch (error) {
        showStatus(chatStatus, error.message, true);
    }
}

async function selectChat(id) {
    activeChatId = id;
    renderChatList();

    try {
        const response = await fetch(`/api/chats/${id}/messages`);
        const messages = await readResponse(response);

        chatMessages.innerHTML = "";

        if (messages.length === 0) {
            renderEmptyChat();
            return;
        }

        messages.forEach(message => {
            addMessage(message.role, message.content, message.sources || []);
        });

    } catch (error) {
        showStatus(chatStatus, error.message, true);
    }
}

async function deleteDocument(id) {
    if (!confirm("Delete this PDF?")) return;

    try {
        const response = await fetch(`/api/documents/${id}`, { method: "DELETE" });
        await readResponse(response);
        await loadDocuments();

    } catch (error) {
        showStatus(documentStatus, error.message, true);
    }
}

async function deleteChat(id) {
    if (!confirm("Delete this chat?")) return;

    try {
        const response = await fetch(`/api/chats/${id}`, { method: "DELETE" });
        await readResponse(response);

        if (activeChatId === id) {
            activeChatId = null;
            renderEmptyChat();
        }

        await loadChats();

    } catch (error) {
        showStatus(chatStatus, error.message, true);
    }
}

uploadButton.addEventListener("click", () => pdfInput.click());
newChatButton.addEventListener("click", createChat);

pdfInput.addEventListener("change", async () => {
    const files = Array.from(pdfInput.files);

    if (files.length === 0) return;

    if (!hasApiKey) {
        showStatus(uploadStatus, "Enter API key first.", true);
        pdfInput.value = "";
        return;
    }

    const formData = new FormData();
    files.forEach(file => formData.append("files", file));

    uploadButton.disabled = true;
    showStatus(uploadStatus, `Uploading ${files.length} PDF${files.length === 1 ? "" : "s"}...`);

    try {
        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });

        const data = await readResponse(response);
        const failures = data.results.filter(result => !result.success);
        const message = failures.length
            ? `Uploaded ${data.uploaded} of ${files.length}. ${failures.map(result => `${result.filename || "PDF"}: ${result.error}`).join(" ")}`
            : `Uploaded ${data.uploaded} PDF${data.uploaded === 1 ? "" : "s"}.`;

        showStatus(uploadStatus, message, failures.length > 0);
        await loadDocuments();

    } catch (error) {
        showStatus(uploadStatus, error.message, true);
    } finally {
        uploadButton.disabled = false;
        pdfInput.value = "";
    }
});

chatForm.addEventListener("submit", async event => {
    event.preventDefault();

    const question = questionInput.value.trim();

    if (!question) return;

    if (!hasApiKey) {
        showStatus(chatStatus, "Enter API key first.", true);
        return;
    }

    if (documents.length === 0) {
        showStatus(chatStatus, "Upload a PDF first.", true);
        return;
    }

    addMessage("user", question);
    questionInput.value = "";
    sendButton.disabled = true;
    requestInProgress = true;

    const pendingMessage = addMessage("assistant", "Thinking...");

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                question,
                chat_id: activeChatId
            })
        });

        const data = await readResponse(response);
        activeChatId = data.chat_id;
        pendingMessage.querySelector(".message-content").innerHTML = renderMarkdown(data.answer);

        const sourceText = renderSources(data.sources || []);
        if (sourceText) {
            const sourceElement = document.createElement("div");
            sourceElement.className = "sources";
            sourceElement.textContent = sourceText;
            pendingMessage.appendChild(sourceElement);
        }

        await loadChats();

    } catch (error) {
        pendingMessage.querySelector(".message-content").textContent = `Error: ${error.message}`;
    } finally {
        sendButton.disabled = false;
        requestInProgress = false;
        questionInput.focus();
    }
});

loadApiKeyStatus();
loadDocuments();
loadChats();
