import { createContext, useContext } from 'react';

/**
 * Whether the surrounding workspace panel is the visible one. Hidden panels stay
 * mounted to keep their UI state, so panels that poll should pause while inactive.
 */
export const PanelActiveContext = createContext(true);

export const usePanelActive = () => useContext(PanelActiveContext);
