interface Props { save: boolean; onChange: (value: boolean) => void }

export default function SaveOption({ save, onChange }: Props) {
  return (
    <div className="save-bar">
      <label className="switch">
        <input type="checkbox" role="switch" checked={save} onChange={(e) => onChange(e.target.checked)} aria-describedby="save-notice" />
        <span className="sw" aria-hidden />
        <span>Save this recording to my history</span>
      </label>
      <p id="save-notice">
        Saved recordings are kept for 7 days and are visible only from this browser. You can delete them any time from History.
        Anonymous scores and timing are recorded for monitoring even when you don’t save.
      </p>
    </div>
  );
}
