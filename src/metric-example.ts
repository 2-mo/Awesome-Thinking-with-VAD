// Two positive frames among ten distinct scores, highest score first.
// Count out-of-order pairs for ROC-AUC and average precision at each positive.
function ranking(positiveRanks: number[]) {
  const frames = Array.from({ length: 10 }, (_, i) => positiveRanks.includes(i + 1));
  const inversions = positiveRanks.reduce((sum, rank, i) => sum + rank - (i + 1), 0);
  const pairs = positiveRanks.length * (frames.length - positiveRanks.length);
  const ap = positiveRanks.reduce((sum, rank, i) => sum + (i + 1) / rank, 0) / positiveRanks.length;
  return { frames, positiveRanks, auc: 1 - inversions / pairs, ap };
}
export const rankings = [ranking([1, 6]), ranking([3, 4])];
