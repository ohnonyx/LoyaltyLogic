import { useState, useRef, useEffect } from 'react';

const API_BASE = 'http://localhost:8000';

function sourceLabel(s) {
  return s.domain || (s.url ? new URL(s.url).hostname.replace('www.', '') : 'source');
}

function GroupedSourceList({ sources, large = false }) {
  const counts = {};
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: large ? 10 : '6px 0' }}>
      {sources.map((s, i) => {
        const domain = sourceLabel(s);
        counts[domain] = (counts[domain] || 0) + 1;
        const totalForDomain = sources.filter(x => sourceLabel(x) === domain).length;
        const label = totalForDomain > 1 ? `${domain} (${counts[domain]})` : domain;
        return large ? (
          <a key={i} href={s.url} target="_blank" rel="noopener noreferrer"
             style={{
               display: 'inline-flex', alignItems: 'center', gap: 6,
               fontFamily: 'var(--mono)', fontSize: 13, color: 'var(--accent-dark)',
               textDecoration: 'none', background: 'var(--card)',
               border: '1px solid var(--rule)', borderRadius: 20,
               padding: '7px 14px', fontWeight: 500,
             }}>
            {label} ↗
          </a>
        ) : (
          <a key={i} href={s.url} target="_blank" rel="noopener noreferrer"
             style={{
               display: 'inline-flex', alignItems: 'center', gap: 4,
               fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--accent-dark)',
               textDecoration: 'none', borderBottom: '1px dotted var(--accent)',
               marginRight: 8, whiteSpace: 'nowrap',
             }}>
            {label} ↗
          </a>
        );
      })}
    </div>
  );
}

function CitedText({ sentence }) {
  return (
    <span>
      {sentence.text}
      {sentence.source_url && (
        <a href={sentence.source_url} target="_blank" rel="noopener noreferrer"
           style={{
             color: 'var(--accent-dark)', textDecoration: 'underline',
             textDecorationColor: 'var(--accent)', fontSize: 12.5,
             marginLeft: 4, whiteSpace: 'nowrap',
           }}>
          {sentence.source_domain || sourceLabel({ url: sentence.source_url })} ↗
        </a>
      )}
      {' '}
    </span>
  );
}

// ----------------------------------------------------------------
// Renders a single CONFLICTING fact (sentence.is_conflicting === true) as
// its own highlighted "SOURCES DISAGREE" box, placed directly under the
// normal (non-conflicting) facts for the SAME field -- e.g. right under
// "Members" or "Point Value" in the diff table, not in a separate panel.
//
// Backend origin: comparison.py's _flag_numeric_conflicts() -- only
// applied to a curated set of subfields (membership_count, point_value)
// where a differing NUMBER reliably means a real disagreement, not two
// different-but-both-true metrics.
// ----------------------------------------------------------------
function ConflictNote({ sentence }) {
  return (
    <div style={{
      background: 'var(--alert-bg)', border: '0.5px solid var(--alert)',
      borderRadius: 8, padding: '8px 12px', marginTop: 6, fontSize: 13,
      color: 'var(--ink)', lineHeight: 1.5,
    }}>
      <div style={{
        fontFamily: 'var(--mono)', fontSize: 10, color: 'var(--alert)',
        letterSpacing: '0.05em', marginBottom: 3, fontWeight: 600,
      }}>
        SOURCES DISAGREE
      </div>
      Also reported: "{sentence.text}"
      {sentence.source_url && (
        <a href={sentence.source_url} target="_blank" rel="noopener noreferrer"
           style={{ color: 'var(--accent-dark)', fontSize: 12, marginLeft: 6, textDecoration: 'underline' }}>
          {sentence.source_domain || sourceLabel({ url: sentence.source_url })} ↗
        </a>
      )}
    </div>
  );
}

function CitedList({ sentences, maxVisible = 3 }) {
  const [expanded, setExpanded] = useState(false);
  if (!sentences || sentences.length === 0) {
    return <span style={{ color: 'var(--ink-soft)', fontStyle: 'italic', fontSize: 13.5 }}>Not found in sources</span>;
  }

  const normalSentences = sentences.filter(s => !s.is_conflicting);
  const conflictSentences = sentences.filter(s => s.is_conflicting);

  const visible = expanded ? normalSentences : normalSentences.slice(0, maxVisible);
  const hidden = normalSentences.length - maxVisible;

  return (
    <div style={{ fontSize: 14, lineHeight: 1.7, color: 'var(--ink)' }}>
      <span>
        {visible.map((s, i) => <CitedText key={i} sentence={s} />)}
        {!expanded && hidden > 0 && (
          <button
            className="cited-expand-btn"
            onClick={() => setExpanded(true)}
            style={{
              display: 'inline', border: 'none', background: 'none',
              color: 'var(--accent-dark)', fontFamily: 'var(--mono)',
              fontSize: 11, cursor: 'pointer', padding: '0 2px',
              textDecoration: 'underline', textDecorationStyle: 'dotted',
            }}
          >
            +{hidden} more
          </button>
        )}
        {expanded && normalSentences.length > maxVisible && (
          <button
            className="cited-expand-btn"
            onClick={() => setExpanded(false)}
            style={{
              display: 'inline', border: 'none', background: 'none',
              color: 'var(--ink-soft)', fontFamily: 'var(--mono)',
              fontSize: 11, cursor: 'pointer', padding: '0 2px',
              textDecoration: 'underline', textDecorationStyle: 'dotted',
            }}
          >
            show less
          </button>
        )}
      </span>
      {conflictSentences.map((c, i) => <ConflictNote key={'c' + i} sentence={c} />)}
    </div>
  );
}

// ----------------------------------------------------------------
// Maps each diff row to where it lives inside a ProgramProfile, AND
// carries a stable `key` used for empty-field suppression (see
// isFieldEmptyAcrossAll below). Both the row-skip logic and the section-
// header-skip logic key off this list, so there's one source of truth
// for "what fields exist" rather than two definitions that could drift.
// ----------------------------------------------------------------
const DIFF_ROWS = [
  { key: 'basics_brand', section: 'Program Basics', label: 'Brand', get: p => p.program_basics.brand },
  { key: 'basics_type', section: 'Program Basics', label: 'Type', get: p => p.program_basics.program_type },
  { key: 'basics_geography', section: 'Program Basics', label: 'Geography', get: p => p.program_basics.geography },
  { key: 'basics_members', section: 'Program Basics', label: 'Members', get: p => p.program_basics.membership_count },
  { key: 'earn_base_rate', section: 'Earn Mechanics', label: 'Base Rate', get: p => p.earn_mechanics.base_earn_rate },
  { key: 'earn_bonus_categories', section: 'Earn Mechanics', label: 'Bonus Categories', get: p => p.earn_mechanics.bonus_categories },
  { key: 'earn_non_transaction', section: 'Earn Mechanics', label: 'Non-Transaction Earn', get: p => p.earn_mechanics.non_transaction_earn },
  { key: 'burn_redemption', section: 'Burn Mechanics', label: 'Redemption', get: p => p.burn_mechanics.redemption_options },
  { key: 'burn_point_value', section: 'Burn Mechanics', label: 'Point Value', get: p => p.burn_mechanics.point_value },
  { key: 'burn_expiry', section: 'Burn Mechanics', label: 'Expiry Policy', get: p => p.burn_mechanics.expiry_policy },
  { key: 'tiers_names', section: 'Tiers', label: 'Tier Names', get: p => p.tiers.tier_names },
  { key: 'tiers_qualification', section: 'Tiers', label: 'Qualification', get: p => p.tiers.qualification_criteria },
  { key: 'tiers_benefits', section: 'Tiers', label: 'Benefits', get: p => p.tiers.benefits },
  { key: 'digital_mobile_app', section: 'Digital Experience', label: 'Mobile App', get: p => p.digital_experience.mobile_app },
  { key: 'digital_app_ratings', section: 'Digital Experience', label: 'App Ratings', get: p => p.digital_experience.app_ratings },
  { key: 'sentiment_praise', section: 'Member Sentiment', label: 'Common Praise', get: p => p.member_sentiment.common_praise },
  { key: 'sentiment_complaints', section: 'Member Sentiment', label: 'Common Complaints', get: p => p.member_sentiment.common_complaints },
  { key: 'competitive_differentiators', section: 'Competitive Position', label: 'Differentiators', get: p => p.competitive_position.key_differentiators },
  { key: 'competitive_weaknesses', section: 'Competitive Position', label: 'Weaknesses', get: p => p.competitive_position.weaknesses },
];

function isFieldEmptyAcrossAll(row, profiles) {
  return profiles.every(p => (row.get(p) || []).length === 0);
}

const SECTION_TO_CATEGORY = {
  'Earn Mechanics': 'earn_mechanics',
  'Burn Mechanics': 'burn_mechanics',
  'Tiers': 'tiers',
  'Digital Experience': 'digital_experience',
  'Member Sentiment': 'member_sentiment',
  'Competitive Position': 'competitive_position',
};

function DiffTable({ profiles, scorecard }) {
  if (profiles.length !== 2) return null;
  const [left, right] = profiles;
  const visibleRows = DIFF_ROWS.filter(row => !isFieldEmptyAcrossAll(row, profiles));
  let currentSection = null;

  const scoreByCat = {};
  if (scorecard) {
    scorecard.category_scores.forEach(cs => { scoreByCat[cs.category] = cs; });
  }

  const programs = profiles.map(p => p.program);

  return (
    <div style={{
      background: 'var(--card)', border: '0.5px solid var(--rule)',
      borderRadius: 14, padding: '24px 28px', marginBottom: 28,
      boxShadow: '0 1px 2px rgba(27,42,74,0.04)',
    }}>
      <div style={{
        fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--accent-dark)',
        textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: 4,
      }}>
        Side-by-Side Comparison
      </div>
      {scorecard && (
        <div style={{ fontSize: 11, color: 'var(--ink-soft)', marginBottom: 16, lineHeight: 1.5 }}>
          Scores in each section are awarded by counted, stated rules against sourced facts only — not an LLM judgment call.
        </div>
      )}

      <div style={{
        display: 'grid', gridTemplateColumns: '160px 1fr 1fr', gap: 20,
        paddingBottom: 12, marginBottom: 8, borderBottom: '1px solid var(--rule)',
      }}>
        <div />
        <div style={{ fontSize: 15, fontWeight: 500, color: 'var(--ink)' }}>{left.program}</div>
        <div style={{ fontSize: 15, fontWeight: 500, color: 'var(--accent-dark)' }}>{right.program}</div>
      </div>

      {visibleRows.length === 0 ? (
        <div style={{ color: 'var(--ink-soft)', fontStyle: 'italic', fontSize: 13.5, padding: '8px 0' }}>
          No comparable fields were found in sources for either program yet.
        </div>
      ) : visibleRows.map((row, i) => {
        const leftSentences = row.get(left);
        const rightSentences = row.get(right);
        const showSectionHeader = row.section !== currentSection;
        currentSection = row.section;

        const catKey = SECTION_TO_CATEGORY[row.section];
        const cs = catKey ? scoreByCat[catKey] : null;

        return (
          <div key={row.key}>
            {showSectionHeader && (
              <div style={{ marginTop: i === 0 ? 0 : 20, marginBottom: 6 }}>
                <div style={{
                  fontFamily: 'var(--mono)', fontSize: 10, color: 'var(--ink-soft)',
                  letterSpacing: '0.05em', marginBottom: cs ? 6 : 0,
                }}>
                  {row.section.toUpperCase()}
                </div>

                {cs && (
                  <div style={{
                    background: 'var(--page-bg)', borderRadius: 8,
                    padding: '10px 14px', marginBottom: 8,
                    border: '0.5px solid var(--rule)',
                  }}>
                    <div style={{ fontSize: 12, color: 'var(--ink)', lineHeight: 1.5, marginBottom: 8 }}>
                      {cs.reason}
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                      {programs.map(p => {
                        const srcs = cs.program_sources?.[p] || [];
                        return (
                          <div key={p}>
                            <div style={{ fontFamily: 'var(--mono)', fontSize: 11, marginBottom: 4 }}>
                              <span style={{
                                fontWeight: 700,
                                color: cs.winner === p ? 'var(--accent-dark)' : 'var(--ink-soft)',
                              }}>
                                {cs.program_scores[p]} pt
                              </span>
                              <span style={{ color: 'var(--ink-soft)', fontSize: 10 }}>
                                {' '}({cs.program_counts[p]} counted)
                              </span>
                              {cs.winner === p && (
                                <span style={{ color: 'var(--accent-dark)', marginLeft: 4 }}>●</span>
                              )}
                            </div>
                            {srcs.length > 0 ? (
                              <GroupedSourceList sources={srcs} />
                            ) : (
                              <span style={{ fontSize: 10, color: 'var(--ink-soft)', fontStyle: 'italic' }}>
                                No sources
                              </span>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}

            <div style={{
              display: 'grid', gridTemplateColumns: '160px 1fr 1fr', gap: 20,
              padding: '8px 0', borderTop: '0.5px dashed var(--rule)',
            }}>
              <div style={{
                fontFamily: 'var(--mono)', fontSize: 11.5, color: 'var(--ink-soft)',
                paddingTop: 2,
              }}>
                {row.label}
              </div>
              <div><CitedList sentences={leftSentences} /></div>
              <div><CitedList sentences={rightSentences} /></div>
            </div>
          </div>
        );
      })}

      {scorecard && (
        <div style={{
          display: 'grid', gridTemplateColumns: '160px 1fr 1fr', gap: 20,
          padding: '14px 0 0', marginTop: 12, borderTop: '1px solid var(--rule)',
        }}>
          <div style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--ink-soft)', paddingTop: 2 }}>
            TOTAL SCORE
          </div>
          {programs.map(p => (
            <div key={p} style={{
              fontSize: 15, fontWeight: 700,
              color: scorecard.overall_leader === p ? 'var(--accent-dark)' : 'var(--ink)',
            }}>
              {scorecard.total_scores[p]}
              {scorecard.overall_leader === p && (
                <span style={{ color: 'var(--accent-dark)', marginLeft: 6 }}>●</span>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function ScoreCard({ scorecard }) {
  if (!scorecard || scorecard.category_scores.length === 0) return null;
  const programs = Object.keys(scorecard.total_scores);

  return (
    <div style={{
      background: 'var(--card)', border: '0.5px solid var(--rule)',
      borderRadius: 14, padding: '24px 28px', marginBottom: 20,
      boxShadow: '0 1px 2px rgba(27,42,74,0.04)',
    }}>
      <div style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--accent-dark)',
                     textTransform: 'uppercase', letterSpacing: '0.06em', marginBottom: 4 }}>
        Objective Scorecard
      </div>
      <div style={{ fontSize: 12, color: 'var(--ink-soft)', marginBottom: 16, lineHeight: 1.5 }}>
        Points are awarded by counted, stated rules against sourced facts only — not an LLM judgment call.
      </div>

      <div style={{
        display: 'grid', gridTemplateColumns: '180px 1fr 1fr', gap: 16,
        paddingBottom: 10, marginBottom: 6, borderBottom: '1px solid var(--rule)',
      }}>
        <div />
        {programs.map((p, i) => (
          <div key={p} style={{ fontSize: 14, fontWeight: 500,
                                 color: i === 0 ? 'var(--ink)' : 'var(--accent-dark)' }}>
            {p}
          </div>
        ))}
      </div>

      {scorecard.category_scores.map(cs => (
        <div key={cs.category} style={{
          padding: '12px 0', borderTop: '0.5px dashed var(--rule)',
        }}>
          <div style={{ fontSize: 12.5, color: 'var(--ink)', fontWeight: 500, marginBottom: 4 }}>
            {cs.label}
          </div>
          <div style={{ fontSize: 12.5, color: 'var(--ink)', lineHeight: 1.5, marginBottom: 8 }}>
            {cs.reason}
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            {programs.map(p => {
              const srcs = cs.program_sources[p] || [];
              return (
                <div key={p}>
                  <div style={{ fontFamily: 'var(--mono)', fontSize: 11, marginBottom: 4 }}>
                    <span style={{ fontWeight: 600, color: cs.winner === p ? 'var(--accent-dark)' : 'var(--ink-soft)' }}>
                      {cs.program_scores[p]} pt
                    </span>
                    <span style={{ color: 'var(--ink-soft)' }}> ({cs.program_counts[p]})</span>
                    {cs.winner === p && ' ●'}
                  </div>
                  {srcs.length > 0 ? (
                    <GroupedSourceList sources={srcs} />
                  ) : (
                    <span style={{ fontSize: 11, color: 'var(--ink-soft)', fontStyle: 'italic' }}>
                      No sources
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      ))}

      <div style={{
        display: 'grid', gridTemplateColumns: '180px 1fr 1fr', gap: 16,
        padding: '12px 0 0', marginTop: 8, borderTop: '1px solid var(--rule)',
      }}>
        <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink)' }}>Total</div>
        {programs.map(p => (
          <div key={p} style={{
            fontSize: 15, fontWeight: 700,
            color: scorecard.overall_leader === p ? 'var(--accent-dark)' : 'var(--ink)',
          }}>
            {scorecard.total_scores[p]}
            {scorecard.overall_leader === p && ' ●'}
          </div>
        ))}
      </div>
    </div>
  );
}

function FactAnswerCard({ answer }) {
  return (
    <div style={{
      background: 'var(--card)', border: '0.5px solid var(--rule)',
      borderRadius: 14, padding: '28px', boxShadow: '0 1px 2px rgba(27,42,74,0.04)',
    }}>
      <div style={{
        fontFamily: 'var(--mono)', fontSize: 10.5, color: 'var(--ink-soft)',
        letterSpacing: '0.08em', marginBottom: 6,
      }}>
        {answer.program.toUpperCase()}
      </div>
      <div style={{ fontSize: 17, fontWeight: 500, color: 'var(--ink)', marginBottom: 18 }}>
        {answer.question}
      </div>

      <p style={{ fontSize: 15, lineHeight: 1.7, color: 'var(--ink)', margin: '0 0 10px' }}>
        {answer.explanation}
      </p>

      <div style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--ink-soft)', marginBottom: 20 }}>
        confidence: {answer.confidence}
      </div>

      {answer.sources?.length > 0 && (
        <div style={{
          paddingTop: 18, borderTop: '1px solid var(--rule)',
          background: 'var(--page-bg)', margin: '0 -28px -28px', padding: '18px 28px 24px',
          borderRadius: '0 0 14px 14px',
        }}>
          <div style={{ fontFamily: 'var(--mono)', fontSize: 12, color: 'var(--accent-dark)',
                         letterSpacing: '0.07em', marginBottom: 12, fontWeight: 600 }}>
            SOURCES ({answer.sources.length})
          </div>
          <GroupedSourceList sources={answer.sources} large />
        </div>
      )}
    </div>
  );
}

function HistoricalDiffCard({ report }) {
  const diff = report.diff;
  return (
    <div style={{
      background: 'var(--card)', border: '0.5px solid var(--rule)',
      borderRadius: 14, padding: '28px', boxShadow: '0 1px 2px rgba(27,42,74,0.04)',
    }}>
      <div style={{
        fontFamily: 'var(--mono)', fontSize: 10.5, color: 'var(--ink-soft)',
        letterSpacing: '0.08em', marginBottom: 6,
      }}>
        {diff.program.toUpperCase()} — HISTORICAL COMPARISON
      </div>
      <div style={{ fontSize: 17, fontWeight: 500, color: 'var(--ink)', marginBottom: 18 }}>
        {diff.old_date} → {diff.new_date}
      </div>
      <p style={{ fontSize: 15, lineHeight: 1.7, color: 'var(--ink)', margin: '0 0 20px' }}>
        {report.summary}
      </p>
      {diff.changes.length === 0 ? (
        <div style={{ color: 'var(--ink-soft)', fontStyle: 'italic', fontSize: 13.5 }}>
          No detected changes between these two snapshots.
        </div>
      ) : (
        <div>
          <div style={{
            fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--accent-dark)',
            letterSpacing: '0.06em', marginBottom: 12,
          }}>
            {diff.changes.length} CHANGED FIELD(S)
          </div>
          {diff.changes.map((c, i) => (
            <div key={i} style={{ padding: '12px 0', borderTop: '0.5px dashed var(--rule)' }}>
              <div style={{
                fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--accent-dark)', marginBottom: 8,
              }}>
                {c.category} / {c.subfield}
              </div>
              {c.added.map((a, j) => (
                <div key={'a'+j} style={{
                  fontSize: 13.5, color: 'var(--ink)', marginBottom: 6,
                  display: 'flex', gap: 8, alignItems: 'flex-start',
                }}>
                  <span style={{ color: '#2E7D4F', fontWeight: 700, flexShrink: 0 }}>+</span>
                  <span>{a}</span>
                </div>
              ))}
              {c.removed.map((r, j) => (
                <div key={'r'+j} style={{
                  fontSize: 13.5, color: 'var(--ink-soft)', marginBottom: 6,
                  display: 'flex', gap: 8, alignItems: 'flex-start',
                }}>
                  <span style={{ color: 'var(--alert)', fontWeight: 700, flexShrink: 0 }}>−</span>
                  <span style={{ textDecoration: 'line-through' }}>{r}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function HistoricalButton({ program, onResult }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function fetchHistory(daysAgo) {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(
        `${API_BASE}/api/historical/${encodeURIComponent(program)}?days_ago=${daysAgo}`
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Historical lookup failed.');
      onResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ marginTop: 8 }}>
      <button
        onClick={() => fetchHistory(180)}
        disabled={loading}
        style={{
          border: '0.5px solid var(--rule)', borderRadius: 6,
          padding: '5px 10px', background: 'transparent',
          color: 'var(--accent-dark)', fontSize: 11,
          fontFamily: 'var(--mono)', cursor: loading ? 'default' : 'pointer',
          letterSpacing: '0.04em',
        }}
      >
        {loading ? '…' : '⟳ vs 6 months ago'}
      </button>
      {error && (
        <div style={{ fontSize: 11, color: 'var(--alert)', marginTop: 4 }}>{error}</div>
      )}
    </div>
  );
}

function ProgramStub({ program, index }) {
  const stubColors = ['var(--ink)', 'var(--accent-dark)'];
  return (
    <div style={{ flex: 1, minWidth: 0 }}>
      <div style={{
        fontFamily: 'var(--mono)', fontSize: 10.5, color: 'var(--ink-soft)',
        letterSpacing: '0.08em', marginBottom: 4,
      }}>
        PROGRAM {String(index + 1).padStart(2, '0')}
      </div>
      <div style={{ fontSize: 20, fontWeight: 500, color: stubColors[index % 2] }}>
        {program}
      </div>
    </div>
  );
}

function PerforatedDivider() {
  return (
    <div style={{
      position: 'relative', width: 1, alignSelf: 'stretch',
      background: 'repeating-linear-gradient(to bottom, var(--rule) 0 6px, transparent 6px 12px)',
      margin: '0 8px',
    }}>
      <div style={{
        position: 'absolute', top: -8, left: -7, width: 14, height: 14,
        borderRadius: '50%', background: 'var(--page-bg)', border: '0.5px solid var(--rule)',
      }} />
      <div style={{
        position: 'absolute', bottom: -8, left: -7, width: 14, height: 14,
        borderRadius: '50%', background: 'var(--page-bg)', border: '0.5px solid var(--rule)',
      }} />
    </div>
  );
}

const STAGE_LABELS = {
  resolving_query: 'Understanding your request',
  checking_cache: 'Checking cached data',
  scraping: 'Gathering fresh sources',
  embedding: 'Indexing new content',
  extracting: 'Extracting structured facts',
  writing_graph: 'Updating the knowledge graph',
  comparing: 'Building the comparison',
};

const STAGE_ORDER = Object.keys(STAGE_LABELS);

function ProgressTicket({ log }) {
  const currentStage = log.length > 0 ? log[log.length - 1].stage : 'resolving_query';
  const currentIndex = STAGE_ORDER.indexOf(currentStage);
  const recentLines = log.slice(-4);

  return (
    <div style={{ padding: '8px 0 32px' }}>
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        gap: 6, marginBottom: 20,
      }}>
        {STAGE_ORDER.map((stage, i) => (
          <div key={stage} style={{
            width: i === currentIndex ? 22 : 7, height: 7, borderRadius: 4,
            background: i <= currentIndex ? 'var(--accent)' : 'var(--rule)',
            transition: 'all 0.25s ease',
          }} />
        ))}
      </div>

      <div style={{
        fontFamily: 'var(--mono)', fontSize: 12, color: 'var(--accent-dark)',
        letterSpacing: '0.08em', textAlign: 'center', marginBottom: 16,
      }}>
        {(STAGE_LABELS[currentStage] || 'Working').toUpperCase()}…
      </div>

      <div style={{
        maxWidth: 480, margin: '0 auto', background: 'var(--card)',
        border: '0.5px solid var(--rule)', borderRadius: 10, padding: '12px 16px',
      }}>
        {recentLines.length === 0 ? (
          <div style={{ fontFamily: 'var(--mono)', fontSize: 12, color: 'var(--ink-soft)' }}>
            Starting…
          </div>
        ) : recentLines.map((entry, i) => (
          <div key={i} style={{
            fontFamily: 'var(--mono)', fontSize: 12, color: 'var(--ink-soft)',
            lineHeight: 1.7, opacity: i === recentLines.length - 1 ? 1 : 0.5,
          }}>
            {entry.message}
          </div>
        ))}
      </div>
    </div>
  );
}

function TurnContent({ turn, onHistoricalResult }) {
  if (!turn) return null;

  if (turn.queryType === 'standalone_simple' || turn.queryType === 'standalone_multihop') {
    return <FactAnswerCard answer={turn.report} />;
  }

  if (turn.queryType === 'historical_comparison') {
    return <HistoricalDiffCard report={turn.report} />;
  }

  if (turn.queryType === 'comparison') {
    return (
      <div>
        <div style={{
          background: 'var(--card)', border: '0.5px solid var(--rule)',
          borderRadius: 14, padding: '24px 28px', marginBottom: 20,
          boxShadow: '0 1px 2px rgba(27,42,74,0.04)',
        }}>
          <div style={{ display: 'flex', marginBottom: 20 }}>
            {turn.resolvedState.programs.map((p, i) => (
              <div key={p} style={{ display: 'flex', flex: 1 }}>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <ProgramStub program={p} index={i} />
                  {onHistoricalResult && (
                    <HistoricalButton program={p} onResult={onHistoricalResult} />
                  )}
                </div>
                {i < turn.resolvedState.programs.length - 1 && <PerforatedDivider />}
              </div>
            ))}
          </div>

          {turn.resolvedState.persona && (
            <div style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--ink-soft)',
                           letterSpacing: '0.05em', marginBottom: 16 }}>
              FOR: {turn.resolvedState.persona.toUpperCase()}
            </div>
          )}

          <div style={{ fontSize: 15, lineHeight: 1.7, color: 'var(--ink)' }}>
            {turn.report.summary.map((s, i) => <CitedText key={i} sentence={s} />)}
          </div>
        </div>

        <DiffTable profiles={turn.report.profiles} scorecard={turn.report.scorecard} />

        {turn.report.all_sources?.length > 0 && (
          <div style={{
            background: 'var(--card)', border: '0.5px solid var(--rule)',
            borderRadius: 14, padding: '20px 28px', marginTop: 20,
          }}>
            <div style={{ fontFamily: 'var(--mono)', fontSize: 10.5, color: 'var(--ink-soft)',
                           letterSpacing: '0.06em', marginBottom: 10 }}>
              SOURCES ({turn.report.all_sources.length})
            </div>
            <GroupedSourceList sources={turn.report.all_sources} />
          </div>
        )}
      </div>
    );
  }

  return null;
}

function PrintArea({ scope, selectedTurn, turns }) {
  if (!scope) return null;

  return (
    <div className="print-only" style={{ display: 'none' }}>
      <div style={{ marginBottom: 24 }}>
        <div style={{ fontSize: 11, letterSpacing: '0.1em', color: '#9A5418', marginBottom: 4 }}>
          LOYALTY PROGRAM COMPARISON
        </div>
        <h1 style={{ fontSize: 22, margin: 0 }}>
          {scope === 'latest' ? 'Comparison Report' : 'Full Conversation Report'}
        </h1>
        <div style={{ fontSize: 11, color: '#6B6357', marginTop: 4 }}>
          Generated {new Date().toLocaleString()}
        </div>
      </div>

      {scope === 'latest' && <TurnContent turn={selectedTurn} onHistoricalResult={null} />}

      {scope === 'whole_chat' && turns.map((t, i) => (
        <div key={t.id} style={{ marginBottom: 40, pageBreakAfter: i < turns.length - 1 ? 'always' : 'auto' }}>
          <div style={{ fontSize: 13, fontWeight: 600, color: '#9A5418', marginBottom: 12 }}>
            Turn {i + 1}
          </div>
          <TurnContent turn={t} onHistoricalResult={null} />
        </div>
      ))}
    </div>
  );
}

function ChatBubble({ role, text, turnId, isSelected, onClick }) {
  const isUser = role === 'user';
  const isClickable = !isUser && !!turnId;
  return (
    <div
      onClick={isClickable ? onClick : undefined}
      style={{
        alignSelf: isUser ? 'flex-end' : 'flex-start', maxWidth: '78%',
        background: isUser ? 'var(--ink)' : 'var(--card)',
        color: isUser ? 'var(--page-bg)' : 'var(--ink)',
        border: isUser ? 'none' : `0.5px solid ${isSelected ? 'var(--accent)' : 'var(--rule)'}`,
        borderRadius: 10, padding: '10px 14px', fontSize: 14, lineHeight: 1.5,
        cursor: isClickable ? 'pointer' : 'default',
        display: 'flex', alignItems: 'center', gap: 8,
      }}>
      <span>{text}</span>
      {isClickable && (
        <span style={{
          fontFamily: 'var(--mono)', fontSize: 10, color: 'var(--accent-dark)',
          whiteSpace: 'nowrap', opacity: isSelected ? 1 : 0.6,
        }}>
          {isSelected ? '● viewing' : '○ view'}
        </span>
      )}
    </div>
  );
}

const COMPARISON_PHRASES = [
  (programs, persona) => `Here's how ${programs.join(' and ')} stack up${persona ? ` for a ${persona}` : ''}.`,
  (programs, persona) => `I put together a side-by-side of ${programs.join(' and ')}${persona ? `, with a ${persona} in mind` : ''}.`,
  (programs, persona) => `Done comparing ${programs.join(' and ')}${persona ? ` for a ${persona}` : ''} -- take a look below.`,
];

const STANDALONE_PHRASES = [
  (program) => `Here's what I found on ${program}.`,
  (program) => `Got it -- here's the answer for ${program}.`,
  (program) => `Looked that up for ${program}.`,
];

function buildSummaryMessage(queryType, data, turnIndexForVariation) {
  const isStandalone = queryType === 'standalone_simple' || queryType === 'standalone_multihop';
  if (isStandalone) {
    const program = data.report?.program || data.state.programs.join(', ');
    const phrase = STANDALONE_PHRASES[turnIndexForVariation % STANDALONE_PHRASES.length];
    return phrase(program);
  }
  const phrase = COMPARISON_PHRASES[turnIndexForVariation % COMPARISON_PHRASES.length];
  return phrase(data.state.programs, data.state.persona);
}

export default function App() {
  const [sessionId] = useState(() => 'session-' + Math.random().toString(36).slice(2, 10));
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [turns, setTurns] = useState([]);
  const [selectedTurnId, setSelectedTurnId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [progressLog, setProgressLog] = useState([]);
  const [historicalResult, setHistoricalResult] = useState(null);
  const [showDownloadMenu, setShowDownloadMenu] = useState(false);
  const [printScope, setPrintScope] = useState(null); // 'whole_chat' | 'latest' | null
  const [showCacheChoiceMenu, setShowCacheChoiceMenu] = useState(false);
  const [cachePreview, setCachePreview] = useState(null);
  const scrollRef = useRef(null);
  const inputRowRef = useRef(null);
  const [popupAnchorBottom, setPopupAnchorBottom] = useState(60);
  const [popupAnchorRight, setPopupAnchorRight] = useState(20);

  useEffect(() => {
    if (showCacheChoiceMenu && inputRowRef.current) {
      const rect = inputRowRef.current.getBoundingClientRect();
      setPopupAnchorBottom(window.innerHeight - rect.top + 8);
      setPopupAnchorRight(window.innerWidth - rect.right);
    }
  }, [showCacheChoiceMenu]);

  const selectedTurn = turns.find(t => t.id === selectedTurnId) || null;

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, selectedTurnId]);

  function formatCacheButtonLabel(matchedPrograms) {
    if (!matchedPrograms || matchedPrograms.length === 0) {
      return 'Use cache (faster)';
    }
    const pieces = matchedPrograms.map(p => {
      const dateText = p.last_scraped_at ? new Date(p.last_scraped_at).toISOString().slice(0, 10) : 'unknown date';
      return `${p.program_name} - last scraped ${dateText}`;
    });
    return `Use cache: ${pieces.join('; ')}`;
  }

  async function maybeShowCachePopup() {
    if (!input.trim()) return;
    try {
      const res = await fetch(`${API_BASE}/api/cache-preview?message=${encodeURIComponent(input)}`);
      const data = await res.json();
      if (data.has_all_cached) {
        setCachePreview(data);
        setShowCacheChoiceMenu(true);
      } else {
        setCachePreview(null);
        send(false);
      }
    } catch (e) {
      setCachePreview(null);
      setShowCacheChoiceMenu(true);
    }
  }

  async function send(forceRescrape) {
    const text = input.trim();
    if (!text || loading) return;
    setInput('');
    setError(null);
    setMessages(m => [...m, { role: 'user', text }]);
    setLoading(true);
    setProgressLog([]);
    setHistoricalResult(null);

    const url = `${API_BASE}/api/compare/stream?` + new URLSearchParams({
      message: text, session_id: sessionId, force_rescrape: forceRescrape,
    });
    const source = new EventSource(url);

    source.addEventListener('progress', (event) => {
      const data = JSON.parse(event.data);
      setProgressLog(log => [...log, data]);
    });

    source.addEventListener('done', (event) => {
      const data = JSON.parse(event.data);
      const turnId = 'turn-' + Date.now() + '-' + Math.random().toString(36).slice(2, 6);
      const queryType = data.query_type || 'comparison';

      const newTurn = { id: turnId, queryType, report: data.report, resolvedState: data.state };
      setTurns(t => {
        const updated = [...t, newTurn];
        const summaryMsg = buildSummaryMessage(queryType, data, updated.length - 1);
        setMessages(m => [...m, { role: 'assistant', text: summaryMsg, turnId }]);
        return updated;
      });
      setSelectedTurnId(turnId);
      setLoading(false);
      source.close();
    });

    source.addEventListener('error', (event) => {
      let message = 'Connection to the server was lost.';
      try {
        message = JSON.parse(event.data).message;
      } catch { /* event.data may be empty for a raw connection-level error */ }
      setError(message);
      setMessages(m => [...m, { role: 'assistant', text: `Hmm, I couldn't put that together: ${message}` }]);
      setLoading(false);
      source.close();
    });
  }

  function handleDownloadChoice(scope) {
    setShowDownloadMenu(false);
    setPrintScope(scope);
    setTimeout(() => window.print(), 50);
  }

  return (
    <div style={{
      '--page-bg': '#F7F3EA', '--card': '#FFFFFF', '--ink': '#1B2A4A',
      '--ink-soft': '#6B6357', '--rule': '#D8D0BE', '--accent': '#D97D2B',
      '--accent-dark': '#9A5418', '--alert': '#B8453D', '--alert-bg': '#FBEAE7',
      '--mono': '"IBM Plex Mono", "SF Mono", Menlo, monospace',
      background: 'var(--page-bg)', minHeight: '100vh', color: 'var(--ink)',
      fontFamily: '"Inter", -apple-system, sans-serif',
      display: 'flex', flexDirection: 'column', alignItems: 'center', padding: '40px 20px',
    }}>
      <link rel="preconnect" href="https://fonts.googleapis.com" />
      <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500&display=swap" rel="stylesheet" />

      <div style={{ width: '100%', maxWidth: 880 }}>
        <header style={{
          position: 'sticky', top: 0, zIndex: 10,
          background: 'var(--page-bg)', paddingTop: 40, paddingBottom: 20,
          marginBottom: 12, marginTop: -40,
          display: 'flex', alignItems: 'flex-end', justifyContent: 'space-between',
        }}>
          <div>
            <div style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--accent-dark)',
                           letterSpacing: '0.1em', marginBottom: 8 }}>
              LOYALTY PROGRAM COMPARISON
            </div>
            <h1 style={{ fontSize: 26, fontWeight: 500, margin: 0 }}>
              Compare rewards programs, side by side
            </h1>
          </div>

          {turns.length > 0 && (
            <div style={{ position: 'relative' }}>
              <button
                onClick={() => setShowDownloadMenu(v => !v)}
                style={{
                  display: 'flex', alignItems: 'center', gap: 6,
                  border: '0.5px solid var(--rule)', borderRadius: 8,
                  padding: '8px 14px', background: 'var(--card)', color: 'var(--ink)',
                  fontSize: 13, fontWeight: 500, cursor: 'pointer', whiteSpace: 'nowrap',
                }}
              >
                ⬇ Download report
              </button>

              {showDownloadMenu && (
                <>
                  <div
                    onClick={() => setShowDownloadMenu(false)}
                    style={{ position: 'fixed', inset: 0, zIndex: 19 }}
                  />
                  <div style={{
                    position: 'absolute', top: '110%', right: 0, zIndex: 20,
                    background: 'var(--card)', border: '0.5px solid var(--rule)',
                    borderRadius: 10, padding: 16, width: 260,
                    boxShadow: '0 4px 16px rgba(27,42,74,0.12)',
                  }}>
                    <div style={{ fontSize: 13.5, color: 'var(--ink)', marginBottom: 12, lineHeight: 1.5 }}>
                      Do you want to print the whole conversation, or just the report you're currently viewing?
                    </div>
                    <button
                      onClick={() => handleDownloadChoice('whole_chat')}
                      style={{
                        display: 'block', width: '100%', textAlign: 'left',
                        border: 'none', borderRadius: 6, padding: '8px 10px',
                        background: 'var(--page-bg)', color: 'var(--ink)',
                        fontSize: 13, marginBottom: 6, cursor: 'pointer',
                      }}
                    >
                      Whole conversation
                    </button>
                    <button
                      onClick={() => handleDownloadChoice('latest')}
                      style={{
                        display: 'block', width: '100%', textAlign: 'left',
                        border: 'none', borderRadius: 6, padding: '8px 10px',
                        background: 'var(--ink)', color: 'var(--page-bg)',
                        fontSize: 13, cursor: 'pointer',
                      }}
                    >
                      Just this report
                    </button>
                  </div>
                </>
              )}
            </div>
          )}
        </header>

        <div className="no-print" style={{
          background: 'var(--card)', border: '0.5px solid var(--rule)',
          borderRadius: 10, marginBottom: 28, overflow: 'hidden',
        }}>
          {messages.length > 0 && (
            <div style={{
              display: 'flex', flexDirection: 'column', gap: 10,
              padding: '16px 16px 12px', maxHeight: 220, overflowY: 'auto',
              borderBottom: '0.5px solid var(--rule)',
            }}>
              {messages.map((m, i) => (
                <ChatBubble
                  key={i}
                  role={m.role}
                  text={m.text}
                  turnId={m.turnId}
                  isSelected={!!m.turnId && m.turnId === selectedTurnId}
                  onClick={() => { setSelectedTurnId(m.turnId); setHistoricalResult(null); }}
                />
              ))}
              <div ref={scrollRef} />
            </div>
          )}

          <div ref={inputRowRef} style={{ display: 'flex', gap: 10, padding: 6, alignItems: 'center', position: 'relative' }}>
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && input.trim() && !loading && maybeShowCachePopup()}
              placeholder='e.g. "Marriott Bonvoy vs Hilton Honors for a luxury traveller"'
              style={{
                flex: 1, border: 'none', outline: 'none', background: 'transparent',
                fontSize: 14, padding: '8px 10px', color: 'var(--ink)', fontFamily: 'inherit',
              }}
            />

            <button
              onClick={() => input.trim() && maybeShowCachePopup()}
              disabled={loading || !input.trim()}
              style={{
                border: 'none', borderRadius: 8, padding: '8px 18px',
                background: loading ? 'var(--rule)' : 'var(--ink)', color: 'var(--page-bg)',
                fontSize: 13, fontWeight: 500,
                cursor: (loading || !input.trim()) ? 'default' : 'pointer',
              }}
            >
              {loading ? '…' : 'Ask'}
            </button>

            {showCacheChoiceMenu && (
              <>
                <div
                  onClick={() => { setShowCacheChoiceMenu(false); setCachePreview(null); }}
                  style={{ position: 'fixed', inset: 0, zIndex: 29 }}
                />
                <div style={{
                  position: 'fixed', zIndex: 30,
                  bottom: popupAnchorBottom, right: popupAnchorRight,
                  background: 'var(--card)', border: '0.5px solid var(--rule)',
                  borderRadius: 10, padding: 16, width: 280,
                  boxShadow: '0 4px 16px rgba(27,42,74,0.12)',
                }}>
                  <div style={{ fontSize: 13.5, color: 'var(--ink)', marginBottom: 12, lineHeight: 1.5 }}>
                    Use cached data where available, or fetch fresh data for everything in this query?
                  </div>
                  <button
                    onClick={() => { setShowCacheChoiceMenu(false); setCachePreview(null); send(false); }}
                    style={{
                      display: 'block', width: '100%', textAlign: 'left',
                      border: 'none', borderRadius: 6, padding: '8px 10px',
                      background: 'var(--ink)', color: 'var(--page-bg)',
                      fontSize: 13, marginBottom: 6, cursor: 'pointer',
                      whiteSpace: 'normal', lineHeight: 1.35,
                    }}
                  >
                    {formatCacheButtonLabel(cachePreview?.matched_programs)}
                  </button>
                  <button
                    onClick={() => { setShowCacheChoiceMenu(false); setCachePreview(null); send(true); }}
                    style={{
                      display: 'block', width: '100%', textAlign: 'left',
                      border: 'none', borderRadius: 6, padding: '8px 10px',
                      background: 'var(--page-bg)', color: 'var(--ink)',
                      fontSize: 13, cursor: 'pointer',
                    }}
                  >
                    Force rescrape (slower, fresh data)
                  </button>
                </div>
              </>
            )}
          </div>
        </div>

        {error && (
          <div style={{ color: 'var(--alert)', fontSize: 13, marginBottom: 16 }}>{error}</div>
        )}

        <div className="no-print">
          {loading && <ProgressTicket log={progressLog} />}

          {!loading && selectedTurn && (
            <div>
              <TurnContent
                turn={selectedTurn}
                onHistoricalResult={(result) => setHistoricalResult(result)}
              />
              {historicalResult && (
                <div style={{ marginTop: 20 }}>
                  <div style={{
                    fontFamily: 'var(--mono)', fontSize: 10.5, color: 'var(--ink-soft)',
                    letterSpacing: '0.06em', marginBottom: 10,
                    display: 'flex', justifyContent: 'space-between', alignItems: 'center',
                  }}>
                    <span>HISTORICAL DIFF</span>
                    <button
                      onClick={() => setHistoricalResult(null)}
                      style={{
                        border: 'none', background: 'none', color: 'var(--ink-soft)',
                        fontSize: 12, cursor: 'pointer', fontFamily: 'var(--mono)',
                      }}
                    >
                      ✕ dismiss
                    </button>
                  </div>
                  <HistoricalDiffCard report={historicalResult} />
                </div>
              )}
            </div>
          )}

          {!loading && !selectedTurn && (
            <div style={{ textAlign: 'center', padding: '60px 0', color: 'var(--ink-soft)', fontSize: 14 }}>
              Ask about any two programs to get started.
            </div>
          )}
        </div>
      </div>

      <PrintArea scope={printScope} selectedTurn={selectedTurn} turns={turns} />

      <style>{`
        @media print {
          .no-print { display: none !important; }
          .print-only { display: block !important; }
          body { background: white !important; }
          .cited-expand-btn { display: none !important; }
        }
        @media screen {
          .print-only { display: none !important; }
        }
      `}</style>
    </div>
  );
}