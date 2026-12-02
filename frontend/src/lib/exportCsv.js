/**
 * Builds a report's CSV in the browser and saves it. Used for fresh and saved
 * reports alike, so the export does not depend on the backend still holding the
 * report in memory.
 */
export function downloadCsv(report) {
  const rows = [
    ["criterion", "value", "uncertainty", "tsi_px", "sigma_hat_px", "decision"],
    ...report.measurements.map((m) => [
      m.criterion_key,
      m.value,
      m.uncertainty,
      m.tsi,
      m.rmse,
      m.decision,
    ]),
  ];
  const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], {
    type: "text/csv",
  });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `report-${report.id.slice(0, 8)}.csv`;
  link.click();
  URL.revokeObjectURL(link.href);
}
