/** The line under the question box about free questions, or null when there is nothing true to say. */
export function freeQuestionsText(left: number | null | undefined, perDay?: number): string | null {
  if (left === null || left === undefined) return null;
  if (left === 0) return "No free questions left today. Add your own Anthropic key to keep going.";
  const of = perDay !== undefined && perDay >= left ? ` of ${perDay}` : "";
  return `${left}${of} free question${left === 1 ? "" : "s"} left today`;
}
