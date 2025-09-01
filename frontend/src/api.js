// frontend/src/api.js
import ky from "ky";

const base = "http://127.0.0.1:8000";

export const API = ky.create({ prefixUrl: base, retry: 0 });

export async function health() {
  return API.get("health").json();
}
export async function ingest() {
  return API.post("ingest").json();
}
export async function recommend(query) {
  return API.post("recommend", { json: { query } }).json();
}
