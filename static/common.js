// 사용자가 쓴 글을 innerHTML에 넣기 전에 반드시 거친다 (<script> 등이 실행되지 않게)
function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function formatDate(iso) {
  return new Date(iso).toLocaleString("ko-KR", {
    year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit",
  });
}

function tagsHtml(tags) {
  return tags.map((t) => `<span class="tag">#${escapeHtml(t)}</span>`).join(" ");
}
