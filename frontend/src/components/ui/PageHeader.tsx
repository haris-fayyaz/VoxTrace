export default function PageHeader({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <header>
      <h1 className="pt">{title}</h1>
      <p className="lead">{subtitle}</p>
    </header>
  );
}
