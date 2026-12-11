// 여러 화면이 같이 쓰는 작은 도우미 함수들

// 사용자가 쓴 글에 <script> 같은 게 들어 있어도 실행되지 않고 글자로만 보이게 바꾼다
function esc(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

// "2026-12-11T07:31:00+00:00" → "2026. 12. 11. 오후 4:31" (내 PC 시간대 기준)
function formatDate(iso) {
  return new Date(iso).toLocaleString("ko-KR", {
    year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit",
  });
}

// ["flask", "질문"] → 태그 배지 HTML
function tagsHtml(tags) {
  return tags.map((t) => `<span class="tag">#${esc(t)}</span>`).join(" ");
}
