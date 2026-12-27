export interface FileType {
  name: string;
  path: string;
  type: 'file' | 'directory';
  size: number;
  modified: string;
  mime_type: string | null;
}

export interface TextPreview {
  type: 'text';
  content: string;
  /** The file is larger than the server's preview cap; content is its start. */
  truncated?: boolean;
  /** Full file size in bytes, sent with `truncated`. */
  total_size?: number;
}

export interface BinaryPreview {
  type: 'binary';
  metadata: FileType;
}

export interface ImagePreview {
  type: 'image';
  content: string; // Blob URL
}

export interface Model3DPreview {
  type: 'model3d';
  // GLB/USDZ: blob URL (authenticated fetch, self-contained binary formats)
  // glTF: direct workspace URL (preserves relative URI resolution for sibling files)
  content: string;
  mime_type: string;
}

export interface MediaPreview {
  type: 'pdf' | 'audio' | 'video';
  content: string; // blob URL
}

export type FilePreview =
  TextPreview | BinaryPreview | ImagePreview | Model3DPreview | MediaPreview;
