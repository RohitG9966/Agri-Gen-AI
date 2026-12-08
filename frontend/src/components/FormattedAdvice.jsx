function renderInlineFormatting(text) {
  const parts = text.split(/(\*\*[^*]+\*\*|\*[^*\n]+\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length > 2) {
      return <em key={idx}>{part.slice(1, -1)}</em>;
    }
    return <span key={idx}>{part}</span>;
  });
}

export default function FormattedAdvice({ text }) {
  const lines = text.split(/\r?\n/);

  return (
    <div className="advice-formatted">
      {lines.map((rawLine, idx) => {
        const line = rawLine.trim();
        if (!line) {
          return <div key={idx} className="advice-spacer" />;
        }

        const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
        if (headingMatch) {
          return (
            <h4 key={idx} className="advice-heading">
              {renderInlineFormatting(headingMatch[1])}
            </h4>
          );
        }

        const numberedHeadingMatch = line.match(/^(\d+\.\s+\*\*[^*]+\*\*.*)$/);
        if (numberedHeadingMatch) {
          return (
            <h4 key={idx} className="advice-heading">
              {renderInlineFormatting(numberedHeadingMatch[1])}
            </h4>
          );
        }

        const bulletMatch = line.match(/^[-*•]\s+(.+)$/);
        if (bulletMatch) {
          return (
            <div key={idx} className="advice-bullet">
              <span className="advice-bullet-dot" aria-hidden="true">
                •
              </span>
              <span>{renderInlineFormatting(bulletMatch[1])}</span>
            </div>
          );
        }

        return (
          <p key={idx} className="advice-paragraph">
            {renderInlineFormatting(line)}
          </p>
        );
      })}
    </div>
  );
}
