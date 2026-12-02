import { useRef, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import { FolderOpen, Mic, UploadCloud } from 'lucide-react';
import { toast } from 'sonner';
import { gsap, prefersReducedMotion } from '../../animations/animationConfig';
import { ACCEPTED_AUDIO, MAX_FILE_BYTES, MAX_FILE_MB } from '../../config/theme';

interface Props { onFile: (f: File) => void; onRecord: () => void }

export default function AudioUploader({ onFile, onRecord }: Props) {
  const [msg, setMsg] = useState<string | null>(null);
  const icon = useRef<SVGSVGElement>(null);

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    accept: ACCEPTED_AUDIO,
    maxSize: MAX_FILE_BYTES,
    multiple: false,
    onDropAccepted: (files) => { setMsg(null); onFile(files[0]); },
    onDropRejected: (rej) => {
      const code = rej[0]?.errors[0]?.code;
      const m = code === 'file-too-large' ? `File is larger than ${MAX_FILE_MB} MB.`
        : code === 'file-invalid-type' ? 'Unsupported format. Use MP3, WAV, M4A, FLAC or OGG.'
        : 'This file could not be used.';
      setMsg(m);
      toast.error(m);
    },
  });

  const hover = (up: boolean) => {
    if (prefersReducedMotion() || !icon.current) return;
    gsap.to(icon.current, { y: up ? -9 : 0, scale: up ? 1.1 : 1, duration: 0.22, ease: 'back.out(2)' });
  };

  return (
    <div {...getRootProps({ className: `drop${isDragActive ? ' over' : ''}`, onMouseEnter: () => hover(true), onMouseLeave: () => hover(false) })}>
      <input {...getInputProps({ 'aria-label': 'Upload an audio file' })} />
      <UploadCloud ref={icon} className="i cloud" />
      <p>{isDragActive ? 'Drop the file here' : <>Drag &amp; drop your audio file<br />or click to browse</>}</p>
      <small>MP3, WAV, M4A, FLAC, OGG · up to {MAX_FILE_MB} MB</small>
      {msg && <div className="drop-err" role="alert">{msg}</div>}
      <div className="or">OR</div>
      <div className="drop-btns">
        <button type="button" className="pill" data-magnetic onClick={(e) => { e.stopPropagation(); onRecord(); }}><Mic className="i" /> Record Audio</button>
        <button type="button" className="pill" data-magnetic onClick={(e) => { e.stopPropagation(); open(); }}><FolderOpen className="i" /> Choose File</button>
      </div>
    </div>
  );
}
