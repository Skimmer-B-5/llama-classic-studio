import { useEffect, useRef, type ReactNode } from 'react';

interface DrawerProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
}

/**
 * Swipeable modal `<dialog>` navigation drawer following Modern Web Guidance:
 * CSS scroll-snap (`x mandatory`), `IntersectionObserver`, scroll-driven backdrop fade
 * with `@supports` + JS fallback, and `scroll-initial-target` fallback.
 */
export function Drawer({ open, onClose, title, children }: DrawerProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const sheetRef = useRef<HTMLElement>(null);
  const wasOpenRef = useRef(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    const scroller = scrollerRef.current;
    const sheet = sheetRef.current;
    if (!dialog || !scroller || !sheet) return;

    const visibleThreshold = 1 / Math.max(window.innerWidth, 1);
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries.at(-1);
        if (!entry) return;
        if (entry.intersectionRatio < visibleThreshold && dialog.open && wasOpenRef.current) {
          wasOpenRef.current = false;
          dialog.close();
          onClose();
        } else if (entry.intersectionRatio >= 0.99) {
          wasOpenRef.current = true;
        }
      },
      { root: dialog, threshold: [visibleThreshold, 0.99] }
    );
    observer.observe(sheet);

    const onScrollFallback = () => {
      const ratio = Math.max(0, Math.min(1, 1 - scroller.scrollLeft / Math.max(sheet.offsetWidth, 1)));
      dialog.style.setProperty('--drawer-backdrop', String(ratio));
    };
    const supportsTimeline = typeof CSS !== 'undefined' && CSS.supports?.('animation-timeline: scroll()');
    if (!supportsTimeline) {
      scroller.addEventListener('scroll', onScrollFallback, { passive: true });
    }

    return () => {
      observer.disconnect();
      if (!supportsTimeline) {
        scroller.removeEventListener('scroll', onScrollFallback);
      }
    };
  }, [onClose]);

  useEffect(() => {
    const dialog = dialogRef.current;
    const scroller = scrollerRef.current;
    if (!dialog || !scroller) return;

    let cancelled = false;
    if (open && !dialog.open) {
      dialog.showModal();
      const supportsInitial =
        typeof CSS !== 'undefined' && CSS.supports?.('scroll-initial-target: nearest');
      (async () => {
        if (!supportsInitial) {
          scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'instant' as ScrollBehavior });
          await new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r())));
        }
        if (!cancelled && dialog.open) {
          scroller.scrollTo({ left: 0, behavior: 'auto' });
        }
      })();
    } else if (!open && dialog.open) {
      scroller.scrollTo({ left: scroller.offsetWidth, behavior: 'auto' });
    }
    return () => {
      cancelled = true;
    };
  }, [open]);

  return (
    <dialog
      ref={dialogRef}
      className="Drawer"
      aria-label={title}
      onClick={(e) => {
        const sheet = sheetRef.current;
        if (sheet && !sheet.contains(e.target as Node)) {
          scrollerRef.current?.scrollTo({ left: scrollerRef.current.offsetWidth, behavior: 'auto' });
        }
      }}
      onCancel={(e) => {
        if (e.cancelable) {
          e.preventDefault();
          scrollerRef.current?.scrollTo({ left: scrollerRef.current.offsetWidth, behavior: 'auto' });
        }
      }}
    >
      <div ref={scrollerRef} className="Drawer-scroller">
        <nav ref={sheetRef} className="Drawer-sheet" aria-label={title}>
          {children}
        </nav>
      </div>
    </dialog>
  );
}
