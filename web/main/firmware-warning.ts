// Asking, before a title runs, whether to play it without the firmware it may need.

import { $ } from './dom';
import { openPanel } from './shell';

const dialogEl = $<HTMLDialogElement>('needs-firmware');
const textEl = $('needs-firmware-text');

export type FirmwareChoice = 'play' | 'install' | 'cancel';

/** Ask whether to play `title` without firmware; Cancel or Escape cancels. */
export function askToPlayWithoutFirmware(title: string): Promise<FirmwareChoice> {
  textEl.textContent = title + ' may need the Switch firmware to run. You can install it in the NAND tab.';
  dialogEl.returnValue = '';
  dialogEl.showModal();
  return new Promise((resolve) => {
    dialogEl.addEventListener('close', () => {
      const choice = dialogEl.returnValue;
      resolve(choice === 'play' || choice === 'install' ? choice : 'cancel');
    }, { once: true });
  });
}

/** Open the NAND tab on its firmware install buttons. */
export function revealFirmwareInstall(): void {
  openPanel('nand');
  const section = $('nand-titles').closest('details');
  if (!section) return;
  section.open = true;
  section.scrollIntoView({ block: 'nearest' });
  section.querySelector('summary')?.focus();
}
