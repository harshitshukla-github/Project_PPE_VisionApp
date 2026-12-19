import { SymbolView, type AndroidSymbol, type SFSymbol } from "expo-symbols";
import type { ColorValue } from "react-native";

/** What the tab bar passes to a tab's `tabBarIcon`. */
export interface TabIconProps {
  color: ColorValue;
  size: number;
  focused: boolean;
}

/**
 * A tab's icon, from expo-symbols (part of SDK 58, and in Expo Go): an SF Symbol on iOS,
 * filled while its tab is selected as iOS tab bars do, and a Material Symbol on Android
 * and the web. The tab bar picks the colour and size, so the icon matches its label.
 */
export function tabIcon(ios: SFSymbol, iosSelected: SFSymbol, android: AndroidSymbol) {
  return function TabIcon({ color, size, focused }: TabIconProps) {
    return (
      <SymbolView
        name={{ ios: focused ? iosSelected : ios, android, web: android }}
        tintColor={color}
        size={size}
        testID="tab-icon"
      />
    );
  };
}
