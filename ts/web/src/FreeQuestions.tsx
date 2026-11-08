import { freeQuestionsText } from "@f1rag/shared";

/** The line under the question box: how many free questions this visitor has left. Hidden once they use their own key. */
export function FreeQuestions({ left, perDay, usingOwnKey }: { left: number | null; perDay?: number; usingOwnKey: boolean }) {
  const text = usingOwnKey ? null : freeQuestionsText(left, perDay);
  return text ? <p className="key-status" data-testid="free-left">{text}</p> : null;
}
